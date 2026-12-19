//! Whole-program linker-driven Direct-DOM island classification and JIR-R rewriting (Phase 5.1B).
//!
//! Runs after `scopes::strip_unused_c0_anchors` on `PreAbi` JIR-R:
//! 1. Structurally discovers the `mires-react` Direct-DOM island runtime (`dom_island_dispatch`,
//!    `dom_island_run_pure`, `dom_island_run_hybrid`, `dom_island_rt`, and `register_component_raw`)
//!    without symbol-substring heuristics, returning immediately when absent.
//! 2. Traces exported root `dom_island_dispatch(raw_props, body_fn, 0)` sites and internal stateful
//!    component registrations (`register_component_raw`), and classifies every function bottom-up
//!    across `Callgraph::sccs` into `PureDom`, `HybridDom`, or `VdomOnly` (fail-closed on
//!    unsupported hooks, `ErrorBoundary`/`Suspense`, unresolved external `useContext`, or
//!    non-portal-safe foreign components).
//! 3. Rewrites supported React hooks (`useState`, `useReducer`, `useRef`, `useMemo`, `useEffect`,
//!    `useLayoutEffect`, `useContext`, `useId`, and `react/compiler-runtime::c`) in functions
//!    reachable from `PureDom`/`HybridDom` roots to check `rt.a` and dispatch to `rt.<method>`,
//!    tags eligible internal components with `PropSet(fn, "__mires_dom", 1_u32)`, and rewrites
//!    `dom_island_dispatch` calls to `dom_island_run_pure`, `dom_island_run_hybrid`, or direct
//!    calls to the component body.

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::{
    ReactArtifactReport, ReactComponentReport, ReactComponentRole, ReactPluginUsage, ReactRenderer,
    ReactRendererReason, REACT_REPORT_SCHEMA,
};
use mires_marker_abi::block::Block;
use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind, Slot};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::semantic::{
    Body, BodySemantic, CallSemantic, ConstTree, DropGlue, GlobalReference, HostPayload, ItemId,
    StandardOperation, TypeId,
};
use mires_object::jir::types::{BoundaryKind, RepresentationCandidate, TypeKind, TypeTable};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::{BytesId, Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, Carrier, CellId, Dominators, Func, InvokeOp, Op, OpKind, PreAbi, RBlockId,
    RCallee, RTerm, Root, ValueId, VerifiedFunc,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::{call_host_intrinsic, is_memo_cache_alloc};
use crate::opt::tx::{try_rewrite_func, TxOutcome};
use crate::opt::witness;

use super::analysis::{match_react_element_objlit, ProgramReactFacts};
use super::callbacks::{
    is_js_arg_prop_get, is_new_js_map_call, js_arg_method_name, unique_block_param_arg,
};
use super::common::{
    build_defs_and_uses, const_u32_val, decode_extern_desc, host_marker_op, is_host_handle_like,
    is_jsx_element_creation_call, is_plain_primitive_scalar, is_react_hook_name,
    resolve_closure_fn_name, single_non_zst_field, synthetic_def, DefsAndUses,
};
use super::eq_synth::{
    emit_branch_bool, emit_prop_get_str, ensure_synth_interns, push_empty_block, SynthIds,
};

pub(super) const DISPATCH_MARKER_PROP: &str = "__mires_dom_island_dispatch_v1";
const BROWSER_ONLY_MARKER_PROP: &str = "__mires_dom_browser_only_v1";
const PLUGINS_MARKER_STR: &str = "__mires_dom_plugins_v1";
const PLUGIN_ARRAY_LEN: usize = 11;
const PLUGIN_SLOT_CTX: usize = 2;
const PLUGIN_SLOT_PORTAL: usize = 3;
const PLUGIN_SLOT_EXTRA_HOOKS: usize = 4;
const PLUGIN_SLOT_CHILD: usize = 5;
const PLUGIN_SLOT_SVG: usize = 6;
const PLUGIN_SLOT_STYLE: usize = 7;
const PLUGIN_SLOT_BOOL_ATTR: usize = 8;
const PLUGIN_SLOT_TPL_PLUGIN: usize = 9;
const PLUGIN_SLOT_TPL_SPECS: usize = 10;
const DOM_CHILD_PROP: &str = "__mires_dom";
const ACTIVE_CTRL_PROP: &str = "a";
const MAX_HOST_EL_COUNT: u32 = 1024;
const MAX_PEEL_DEPTH: usize = 12;
const MAX_CLASSIFY_DEPTH: u8 = 6;
const MAX_FIXPOINT_ITERS: usize = 16;
const MAX_TPL_HOST_NODES: usize = 64;
const MAX_TPL_SLOTS: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IslandMode {
    PureDom,
    HybridDom,
    VdomOnly,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DispatchRequest {
    Auto,
    ForceReact,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RegHelperEligibility {
    FromArg3,
    Fixed(bool),
}

#[derive(Clone, Debug)]
enum DirectBodyCall {
    OneArgRawProps(ItemId, JsName),
    ZeroArg(ItemId, JsName),
    Fallback,
}

#[derive(Clone, Debug)]
struct IslandPluginSite {
    fn_name: JsName,
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct IslandPluginNeeds {
    ctx: bool,
    portal: bool,
    extra_hooks: bool,
    child: bool,
    svg: bool,
    style: bool,
    bool_attr: bool,
    tpl: bool,
}

impl IslandPluginNeeds {
    const fn all() -> Self {
        Self {
            ctx: true,
            portal: true,
            extra_hooks: true,
            child: true,
            svg: true,
            style: true,
            bool_attr: true,
            tpl: false,
        }
    }

    const fn merge(&mut self, other: Self) {
        self.ctx |= other.ctx;
        self.portal |= other.portal;
        self.extra_hooks |= other.extra_hooks;
        self.child |= other.child;
        self.svg |= other.svg;
        self.style |= other.style;
        self.bool_attr |= other.bool_attr;
        self.tpl |= other.tpl;
    }

    const fn fail_closed_dynamic_props(&mut self) {
        self.extra_hooks = true;
        self.style = true;
        self.bool_attr = true;
    }
}

struct IslandRuntime {
    dispatch_fn: JsName,
    run_pure_item: ItemId,
    run_pure_name: JsName,
    run_hybrid_item: ItemId,
    run_hybrid_name: JsName,
    rt_item: ItemId,
    rt_name: JsName,
    register_component_raw: Option<(JsName, bool)>,
    plugins_site: Option<IslandPluginSite>,
    runtime_fns: BTreeSet<JsName>,
    browser_dom_only: bool,
}

struct DiscoveredDispatch {
    run_pure: (ItemId, JsName),
    run_hybrid: (ItemId, JsName),
    rt: (ItemId, JsName),
    browser_dom_only: bool,
}

#[derive(Clone, Debug)]
struct RootCallSite {
    caller: JsName,
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    body_name: JsName,
    cb_fn_name: JsName,
    direct_call: DirectBodyCall,
    request: DispatchRequest,
}

#[derive(Clone, Debug)]
struct RegisteredComponentSite {
    reg_caller: JsName,
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    result_val: Option<ValueId>,
    comp_body: JsName,
    display_name: Option<String>,
    force_react: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ElementTypeKind {
    HostTag,
    Fragment,
    Provider,
    ErrorOrSuspense,
    InternalComp(usize),
    ForeignComp,
}

#[derive(Clone, Copy, Debug)]
struct ElementSite {
    block: RBlockId,
    op_idx: usize,
    result: Option<ValueId>,
    props: Option<ValueId>,
    kind: ElementTypeKind,
    is_create_element: bool,
    inline_child_count: usize,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct IslandFacts {
    has_unsupported_hook: bool,
    calls_supported_hook: bool,
    reads_context: bool,
    provides_context: bool,
    calls_error_or_suspense: bool,
    host_el_count: u32,
    has_keyed_list: bool,
    has_foreign_comp: bool,
    has_unsafe_foreign: bool,
    returns_foreign: bool,
    writes_foreign_to_arg0: bool,
}

struct LocalFuncScan {
    base: IslandFacts,
    local_plugins: IslandPluginNeeds,
    local_host_el_count: u32,
    elements: Vec<ElementSite>,
    direct_callees: Vec<JsName>,
    box_or_memo_closures: Vec<JsName>,
    internal_comp_sites: Vec<usize>,
    indirect_callees: Vec<JsName>,
}

pub(super) struct IslandOutcome {
    pub(super) touched: BTreeSet<JsName>,
    pub(super) report: Option<ReactArtifactReport>,
}

/// Runs whole-program Direct-DOM island discovery, classification, hook rewriting, child tagging,
/// and root dispatch specialization over `live` functions.
#[cfg(test)]
pub(super) fn run(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    run_with_report(
        table,
        funcs,
        live,
        items,
        facts,
        &super::ReactMemoPassStats::default(),
    )
    .touched
}

#[expect(
    clippy::too_many_lines,
    reason = "coordinates whole-program island classification, hook rewriting, child tagging, template synthesis, plugin slicing, and report assembly"
)]
pub(super) fn run_with_report(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    pass_stats: &super::ReactMemoPassStats,
) -> IslandOutcome {
    let Some(runtime) = discover_island_runtime(table, funcs, live, items, facts) else {
        return IslandOutcome {
            touched: BTreeSet::new(),
            report: None,
        };
    };

    let reg_helpers = discover_reg_helpers(
        table,
        funcs,
        live,
        runtime.register_component_raw.as_ref(),
        &runtime.runtime_fns,
    );
    let reg_sites = discover_registered_components(
        table,
        funcs,
        live,
        items,
        &runtime.runtime_fns,
        &reg_helpers,
    );
    let root_sites = discover_root_call_sites(table, funcs, live, items, &runtime);

    if root_sites.is_empty() {
        return IslandOutcome {
            touched: BTreeSet::new(),
            report: None,
        };
    }

    let (island_facts, local_scans, element_ctors) =
        compute_island_facts(table, funcs, live, items, facts, &runtime, &reg_sites);

    let (mut root_modes, mut root_reasons) =
        classify_roots_with_reasons(&root_sites, &island_facts);

    let all_root_bodies: BTreeSet<JsName> =
        root_sites.iter().map(|s| s.body_name.clone()).collect();
    let reachable_by_root = compute_reachability_per_root(
        &all_root_bodies,
        &local_scans,
        &reg_sites,
        &runtime.runtime_fns,
    );

    let mut dom_child_indices =
        classify_dom_children(&reg_sites, &root_modes, &reachable_by_root, &island_facts);

    let active_live = compute_post_inline_live(table, funcs, live, items, facts);

    let mut touched = BTreeSet::new();

    // 1. Rewrite hooks in functions reachable from PureDom / HybridDom roots BEFORE rewriting
    //    dispatch sites so any unexpected rollback fails closed by downgrading reaching roots.
    let hook_targets = collect_hook_rewrite_targets(
        &root_sites,
        &root_modes,
        &local_scans,
        &reg_sites,
        &dom_child_indices,
        &runtime.runtime_fns,
    );

    let direct_hook_fns = if runtime.browser_dom_only {
        compute_direct_hook_fns(
            table,
            funcs,
            &active_live,
            items,
            facts,
            &runtime,
            &root_sites,
            &root_modes,
            &reg_sites,
            &hook_targets,
        )
    } else {
        BTreeSet::new()
    };

    let mut failed_hook_fns = BTreeSet::new();
    let mut staged_direct: Vec<(JsName, VerifiedFunc<PreAbi>, Interns)> = Vec::new();
    for fn_name in &hook_targets {
        if runtime.runtime_fns.contains(fn_name) {
            continue;
        }
        if direct_hook_fns.contains(fn_name) {
            match stage_hook_rewrite_in_func(table, funcs, fn_name, &runtime, true) {
                StagedHookRewrite::Unchanged => {}
                StagedHookRewrite::Staged(staged) => {
                    let (updated, next_interns) = *staged;
                    staged_direct.push((fn_name.clone(), updated, next_interns));
                }
                StagedHookRewrite::RolledBack => {
                    failed_hook_fns.insert(fn_name.clone());
                }
            }
        } else {
            match rewrite_hooks_in_func(table, funcs, fn_name, &runtime) {
                HookRewriteResult::Unchanged => {}
                HookRewriteResult::Committed => {
                    touched.insert(fn_name.clone());
                }
                HookRewriteResult::RolledBack => {
                    failed_hook_fns.insert(fn_name.clone());
                }
            }
        }
    }

    if !failed_hook_fns.is_empty() {
        debug_assert!(
            failed_hook_fns.is_empty(),
            "island hook rewrite rolled back on: {failed_hook_fns:?}"
        );
        for (root_body, reach) in &reachable_by_root {
            if reach.iter().any(|f| failed_hook_fns.contains(f)) {
                root_modes.insert(root_body.clone(), IslandMode::VdomOnly);
                root_reasons.insert(
                    root_body.clone(),
                    Some(ReactRendererReason::HookRewriteRolledBack),
                );
            }
        }
        dom_child_indices =
            classify_dom_children(&reg_sites, &root_modes, &reachable_by_root, &island_facts);

        if !staged_direct.is_empty() {
            let surviving_targets = collect_hook_rewrite_targets(
                &root_sites,
                &root_modes,
                &local_scans,
                &reg_sites,
                &dom_child_indices,
                &runtime.runtime_fns,
            );
            let surviving_direct = compute_direct_hook_fns(
                table,
                funcs,
                &active_live,
                items,
                facts,
                &runtime,
                &root_sites,
                &root_modes,
                &reg_sites,
                &surviving_targets,
            );
            let mut fallback_failed = BTreeSet::new();
            for (fn_name, updated, next_interns) in staged_direct {
                if surviving_direct.contains(&fn_name) {
                    commit_hook_rewrite(table, funcs, &fn_name, &runtime, updated, next_interns);
                    touched.insert(fn_name);
                } else if surviving_targets.contains(&fn_name) {
                    match rewrite_hooks_in_func(table, funcs, &fn_name, &runtime) {
                        HookRewriteResult::Unchanged => {}
                        HookRewriteResult::Committed => {
                            touched.insert(fn_name);
                        }
                        HookRewriteResult::RolledBack => {
                            fallback_failed.insert(fn_name);
                        }
                    }
                }
            }
            if !fallback_failed.is_empty() {
                for (root_body, reach) in &reachable_by_root {
                    if reach.iter().any(|f| fallback_failed.contains(f)) {
                        root_modes.insert(root_body.clone(), IslandMode::VdomOnly);
                        root_reasons.insert(
                            root_body.clone(),
                            Some(ReactRendererReason::HookRewriteRolledBack),
                        );
                    }
                }
                dom_child_indices = classify_dom_children(
                    &reg_sites,
                    &root_modes,
                    &reachable_by_root,
                    &island_facts,
                );
            }
        }
    } else {
        for (fn_name, updated, next_interns) in staged_direct {
            commit_hook_rewrite(table, funcs, &fn_name, &runtime, updated, next_interns);
            touched.insert(fn_name);
        }
    }

    let final_direct_island_fns = if !runtime.browser_dom_only {
        BTreeSet::new()
    } else if failed_hook_fns.is_empty() {
        direct_hook_fns
    } else {
        let final_targets = collect_hook_rewrite_targets(
            &root_sites,
            &root_modes,
            &local_scans,
            &reg_sites,
            &dom_child_indices,
            &runtime.runtime_fns,
        );
        compute_direct_hook_fns(
            table,
            funcs,
            &active_live,
            items,
            facts,
            &runtime,
            &root_sites,
            &root_modes,
            &reg_sites,
            &final_targets,
        )
    };

    // 2. Tag eligible internal Direct-DOM child components (`fn.__mires_dom = 1`).
    touched.extend(tag_dom_children(
        table,
        funcs,
        &reg_sites,
        &dom_child_indices,
    ));

    // 3. Rewrite `dom_island_dispatch(raw_props, body_fn, 0|5)` root call sites.
    touched.extend(rewrite_dispatch_sites(
        table,
        funcs,
        &root_sites,
        &root_modes,
        &runtime,
    ));

    // 3B. Synthesize static DOM templates for PureDom island subgraphs.
    let (tpl_touched, tpl_specs, templates_by_fn) = if runtime.plugins_site.is_some() {
        synthesize_static_templates(
            table,
            funcs,
            &active_live,
            &runtime,
            &root_sites,
            &root_modes,
            &island_facts,
            &local_scans,
            &element_ctors,
            &reg_sites,
            &dom_child_indices,
            &final_direct_island_fns,
        )
    } else {
        (BTreeSet::new(), Vec::new(), BTreeMap::new())
    };
    touched.extend(tpl_touched);

    // 4. Slice unneeded optional Direct-DOM runtime plugins (and inject template specs) in
    //    `dom_island_plugins`.
    let mut final_plugins = IslandPluginNeeds::default();
    if let Some(ref plugins_site) = runtime.plugins_site {
        if let Some(mut needs) = compute_island_plugin_needs(
            funcs,
            &active_live,
            &root_sites,
            &root_modes,
            &island_facts,
            &local_scans,
            &reg_sites,
            &dom_child_indices,
            &runtime.runtime_fns,
        ) {
            needs.tpl = !tpl_specs.is_empty();
            final_plugins = needs;
            if slice_dom_island_plugins(table, funcs, plugins_site, needs, &tpl_specs) {
                touched.insert(plugins_site.fn_name.clone());
            }
        }
    }

    let report = build_island_report(
        table,
        &runtime,
        &active_live,
        &root_sites,
        &root_modes,
        &root_reasons,
        &reg_sites,
        &dom_child_indices,
        &reachable_by_root,
        &island_facts,
        &final_direct_island_fns,
        &templates_by_fn,
        tpl_specs.len() as u32,
        final_plugins,
        pass_stats,
    );

    IslandOutcome {
        touched,
        report: Some(report),
    }
}

// =================================================================================================
// Phase 1: Structural Runtime Discovery
// =================================================================================================

fn discover_island_runtime(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> Option<IslandRuntime> {
    let mut found = None;
    for name in live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        if let Some(discovered) = match_dispatch_fn(func, interns, funcs) {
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

    let register_component_raw = discover_register_component_raw(table, funcs, live);

    let mut roots = vec![
        dispatch_fn.clone(),
        run_pure_name.clone(),
        run_hybrid_name.clone(),
        rt_name.clone(),
    ];
    if let Some((ref reg, _)) = register_component_raw {
        roots.push(reg.clone());
    }
    let runtime_fns = collect_runtime_fns(table, funcs, items, facts, &roots);
    let plugins_site = discover_plugins_site(table, funcs, &runtime_fns);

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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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

fn is_plugins_arrlit_op(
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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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
        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Call { semantic, .. } => {
                        if let Some(HostPayload::Block(bytes_id)) = semantic.host_payload() {
                            if let Some(text) = raw_block_text(interns, *bytes_id) {
                                if text.contains("displayName") {
                                    saw_display_name = true;
                                }
                                if text.contains("__miresRefreshRegister") {
                                    saw_refresh_reg = true;
                                }
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Str(sid)) => {
                        if let Some(s) = interns.str(*sid) {
                            if s.contains("displayName") {
                                saw_display_name = true;
                            }
                            if s.contains("__miresRefreshRegister") {
                                saw_refresh_reg = true;
                            }
                        }
                    }
                    OpKind::Const(ConstTree::Reference(inner)) => {
                        if let ConstTree::Str(sid) = inner.as_ref() {
                            if let Some(s) = interns.str(*sid) {
                                if s.contains("displayName") {
                                    saw_display_name = true;
                                }
                                if s.contains("__miresRefreshRegister") {
                                    saw_refresh_reg = true;
                                }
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
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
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
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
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
                                    resolve_closure_fn_name(func.values[arg].ty, interns, items)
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
pub(super) fn discover_standalone_registered_components(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
) -> Vec<(JsName, Option<String>)> {
    let Some(raw_reg) = discover_register_component_raw(table, funcs, live) else {
        return Vec::new();
    };
    let skip_fns = BTreeSet::from([raw_reg.0.clone()]);
    let reg_helpers = discover_reg_helpers(table, funcs, live, Some(&raw_reg), &skip_fns);
    discover_registered_components(table, funcs, live, items, &skip_fns, &reg_helpers)
        .into_iter()
        .map(|s| (s.comp_body, s.display_name))
        .collect()
}

fn discover_reg_helpers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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

fn discover_registered_components(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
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
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let du = build_defs_and_uses(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.plain_ops.iter().enumerate() {
                if let Some((comp_body, display_name, force_react)) =
                    match_reg_call(op, func, interns, &du.defs, items, reg_helpers)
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
                    match_reg_call(inv.as_op(), func, interns, &du.defs, items, reg_helpers)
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

fn discover_root_call_sites(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    runtime: &IslandRuntime,
) -> Vec<RootCallSite> {
    let mut sites = Vec::new();
    for caller in live {
        if runtime.runtime_fns.contains(caller) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(caller),
            table.get(caller).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let du = build_defs_and_uses(func);
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.plain_ops.iter().enumerate() {
                if let Some(site) = match_dispatch_call_site(
                    caller, bi, oi, false, op, func, interns, &du.defs, table, funcs, items,
                    runtime,
                ) {
                    sites.push(site);
                }
            }
            if let Some(inv) = blk.invoke_op() {
                if let Some(site) = match_dispatch_call_site(
                    caller,
                    bi,
                    blk.plain_ops.len(),
                    true,
                    inv.as_op(),
                    func,
                    interns,
                    &du.defs,
                    table,
                    funcs,
                    items,
                    runtime,
                ) {
                    sites.push(site);
                }
            }
        }
    }
    sites
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches a single dom_island_dispatch call site against caller IR and program tables"
)]
fn match_dispatch_call_site(
    caller: &JsName,
    block: RBlockId,
    op_idx: usize,
    is_invoke: bool,
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    runtime: &IslandRuntime,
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
    if interns.str(*link_name) != Some(runtime.dispatch_fn.as_str()) {
        return None;
    }
    if args.len() != 3 {
        return None;
    }
    let request = match const_u32_val(func, &interns.types, defs, args[2]) {
        Some(0) => DispatchRequest::Auto,
        Some(5) => DispatchRequest::ForceReact,
        _ => return None,
    };
    let (cb_fn_name, body_name, direct_call) =
        trace_body_fn(func, interns, defs, args[1], table, funcs, items, 0)?;

    // Check caller result type compatibility for direct VdomOnly rewrite.
    let direct_call = match direct_call {
        DirectBodyCall::Fallback => DirectBodyCall::Fallback,
        other => {
            let res_ok = op
                .result
                .is_none_or(|r| is_host_handle_like(&interns.types, func.values[r].ty));
            if res_ok {
                other
            } else {
                DirectBodyCall::Fallback
            }
        }
    };

    Some(RootCallSite {
        caller: caller.clone(),
        block,
        op_idx,
        is_invoke,
        body_name,
        cb_fn_name,
        direct_call,
        request,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "recursively traces Once/Init/Callback1 wrappers with bounded depth"
)]
fn trace_body_fn(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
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
            let once_fn = resolve_closure_fn_name(func.values[*args.first()?].ty, interns, items)?;
            let (Some(Ok(of)), Some(oi)) = (
                funcs.get(&once_fn),
                table.get(&once_fn).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            let ret_v = unique_return_value(of)?;
            let odu = build_defs_and_uses(of);
            trace_body_fn(of, oi, &odu.defs, ret_v, table, funcs, items, depth + 1)
        }
        Some(HostIntrinsic::Callback1) => {
            let OpKind::Call { args, .. } = &def_op.kind else {
                return None;
            };
            let cb_fn_name =
                resolve_closure_fn_name(func.values[*args.first()?].ty, interns, items)?;
            let (body_name, direct_call) = unwrap_forwarding_body(&cb_fn_name, table, funcs);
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
            let (Some(Ok(hf)), Some(hi)) = (
                funcs.get(&helper_name),
                table.get(&helper_name).and_then(|it| it.jir.interns()),
            ) else {
                return None;
            };
            let ret_v = unique_return_value(hf)?;
            let hdu = build_defs_and_uses(hf);
            trace_body_fn(hf, hi, &hdu.defs, ret_v, table, funcs, items, depth + 1)
        }
    }
}

/// If `cb_fn_name` is a thin forwarding closure simply delegating to a direct component body
/// function `body_name(raw_props)` or `body_name()`, unwraps to `body_name` and classifies how
/// `VdomOnly` can directly call it.
fn unwrap_forwarding_body(
    cb_fn_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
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

fn unique_return_value(func: &Func) -> Option<ValueId> {
    let mut ret: Option<ValueId> = None;
    for blk in &func.blocks {
        if let RTerm::Return(Some(v)) = blk.term {
            if ret.is_some_and(|r| r != v) {
                return None;
            }
            ret = Some(v);
        }
    }
    ret
}

// =================================================================================================
// Phase 3: Whole-Program Bottom-Up Classification
// =================================================================================================

#[derive(Clone, Copy, Debug)]
struct ElementCtorSummary {
    type_param: usize,
    props_param: Option<usize>,
    key_param: Option<usize>,
    /// `true` iff this helper directly constructs a React element with `ref: null`, passes its
    /// `props` and optional `key` directly without mutation/coercion, and performs no side effects
    /// (safe to match as a host element during Static DOM Template synthesis).
    template_safe: bool,
}

fn discover_element_ctor_wrappers(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    runtime: &IslandRuntime,
) -> BTreeMap<JsName, ElementCtorSummary> {
    let mut ctors: BTreeMap<JsName, ElementCtorSummary> = BTreeMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for name in live {
            if ctors.contains_key(name) || runtime.runtime_fns.contains(name) {
                continue;
            }
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(name),
                table.get(name).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            let params = &func.blocks[RBlockId(0)].params;
            if params.is_empty() {
                continue;
            }
            let Some(ret_v) = unique_return_value(func) else {
                continue;
            };
            let du = build_defs_and_uses(func);
            let peeled_ret = peel_value(func, interns, &du.defs, ret_v);
            let Some((rbi, roi)) = du.defs[peeled_ret] else {
                continue;
            };
            let Some(ret_op) = func.blocks[rbi].op(roi) else {
                continue;
            };

            let mut disqualified = false;
            let mut elem_ops = 0usize;
            for (bi, blk) in func.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    if supported_hook_method(op, interns).is_some()
                        || is_unsupported_hook_call(op, interns)
                        || is_create_context_call(op, interns)
                        || is_error_or_suspense_op(op, interns)
                    {
                        disqualified = true;
                        break;
                    }
                    if match_react_element_objlit(op, func, interns, &du.defs).is_some()
                        || match_jsx_call(op, interns).is_some()
                    {
                        elem_ops += 1;
                        if (bi, oi) != (rbi, roi) {
                            disqualified = true;
                            break;
                        }
                    }
                }
                if disqualified {
                    break;
                }
            }
            if disqualified {
                continue;
            }

            let param_idx_of = |v: ValueId| -> Option<usize> {
                let p = peel_value(func, interns, &du.defs, v);
                params.iter().position(|&ep| ep == p)
            };

            let summary = if let Some(rel) =
                match_react_element_objlit(ret_op, func, interns, &du.defs)
            {
                if elem_ops != 1 {
                    None
                } else {
                    let direct_key = param_idx_of(rel.key).is_some()
                        || is_null_or_undef_val(func, interns, &du.defs, rel.key);
                    let null_ref = !is_element_clone_objlit(func, interns, &du.defs, rel)
                        && !react_element_objlit_ref(ret_op, func, interns, &du.defs)
                            .is_some_and(|rv| !is_null_or_undef_val(func, interns, &du.defs, rv));
                    param_idx_of(rel.tag_or_comp).map(|type_param| {
                        let props_param = param_idx_of(rel.props);
                        let key_param = param_idx_of(rel.key).or_else(|| {
                            if is_null_or_undef_val(func, interns, &du.defs, rel.key) {
                                None
                            } else {
                                (0..params.len())
                                    .find(|&i| i != type_param && Some(i) != props_param)
                            }
                        });
                        ElementCtorSummary {
                            type_param,
                            props_param,
                            key_param,
                            template_safe: direct_key && null_ref && props_param.is_some(),
                        }
                    })
                }
            } else if let Some(jsx_kind) = match_jsx_call(ret_op, interns) {
                if elem_ops != 1 || jsx_kind.is_create_element {
                    None
                } else if let OpKind::Call { args, .. } = &ret_op.kind {
                    args.first()
                        .and_then(|&a0| param_idx_of(a0))
                        .map(|type_param| {
                            let props_param = args.get(1).and_then(|&a1| param_idx_of(a1));
                            let key_param = args.get(2).and_then(|&a2| param_idx_of(a2));
                            let direct_key = args.len() <= 2
                                || key_param.is_some()
                                || args.get(2).is_some_and(|&a2| {
                                    is_null_or_undef_val(func, interns, &du.defs, a2)
                                });
                            ElementCtorSummary {
                                type_param,
                                props_param,
                                key_param,
                                template_safe: direct_key && props_param.is_some(),
                            }
                        })
                } else {
                    None
                }
            } else if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &ret_op.kind
            {
                if elem_ops != 0 {
                    None
                } else if let Some(inner) = interns.str(*link_name).and_then(|s| ctors.get(s)) {
                    args.get(inner.type_param)
                        .and_then(|&at| param_idx_of(at))
                        .map(|type_param| {
                            let props_param = inner
                                .props_param
                                .and_then(|ip| args.get(ip))
                                .and_then(|&ap| param_idx_of(ap));
                            let key_param = inner
                                .key_param
                                .and_then(|ik| args.get(ik))
                                .and_then(|&ak| param_idx_of(ak));
                            let direct_key =
                                inner.key_param.is_none()
                                    || key_param.is_some()
                                    || inner.key_param.and_then(|ik| args.get(ik)).is_some_and(
                                        |&ak| is_null_or_undef_val(func, interns, &du.defs, ak),
                                    );
                            ElementCtorSummary {
                                type_param,
                                props_param,
                                key_param,
                                template_safe: inner.template_safe
                                    && direct_key
                                    && props_param.is_some(),
                            }
                        })
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(s) = summary {
                ctors.insert(name.clone(), s);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    ctors
}

fn compute_island_facts(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    runtime: &IslandRuntime,
    reg_sites: &[RegisteredComponentSite],
) -> (
    BTreeMap<JsName, IslandFacts>,
    BTreeMap<JsName, LocalFuncScan>,
    BTreeMap<JsName, ElementCtorSummary>,
) {
    let element_ctors = discover_element_ctor_wrappers(table, funcs, live, runtime);
    let mut reg_by_caller: BTreeMap<JsName, Vec<usize>> = BTreeMap::new();
    let mut reg_by_loc: BTreeMap<(JsName, RBlockId, usize), usize> = BTreeMap::new();
    for (idx, site) in reg_sites.iter().enumerate() {
        reg_by_caller
            .entry(site.reg_caller.clone())
            .or_default()
            .push(idx);
        reg_by_loc.insert((site.reg_caller.clone(), site.block, site.op_idx), idx);
    }

    let mut local_scans: BTreeMap<JsName, LocalFuncScan> = BTreeMap::new();
    let mut island_facts: BTreeMap<JsName, IslandFacts> = BTreeMap::new();

    for name in live {
        if runtime.runtime_fns.contains(name) || element_ctors.contains_key(name) {
            continue;
        }
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(name),
            table.get(name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let scan = scan_local_func(
            name,
            func,
            interns,
            table,
            funcs,
            items,
            facts,
            runtime,
            &element_ctors,
            reg_sites,
            &reg_by_caller,
            &reg_by_loc,
        );
        island_facts.insert(name.clone(), scan.base.clone());
        local_scans.insert(name.clone(), scan);
    }

    // Build deterministic bottom-up SCC traversal order covering all non-runtime live functions.
    let mut scc_order: Vec<Vec<JsName>> = Vec::new();
    let mut in_scc: BTreeSet<JsName> = BTreeSet::new();
    for scc in &facts.graph.sccs {
        let members: Vec<JsName> = scc
            .iter()
            .filter(|m| local_scans.contains_key(*m))
            .cloned()
            .collect();
        if !members.is_empty() {
            for m in &members {
                in_scc.insert(m.clone());
            }
            scc_order.push(members);
        }
    }
    for name in local_scans.keys() {
        if !in_scc.contains(name) {
            scc_order.push(vec![name.clone()]);
        }
    }

    for _ in 0..MAX_FIXPOINT_ITERS {
        let mut progress = false;
        for scc in &scc_order {
            let scc_set: BTreeSet<&JsName> = scc.iter().collect();
            let mut merged = IslandFacts::default();
            let mut local_hosts_sum = 0u32;
            let mut external_callees: BTreeSet<JsName> = BTreeSet::new();
            let mut per_member_foreign: BTreeMap<JsName, (bool, bool, bool)> = BTreeMap::new();

            for m in scc {
                let scan = &local_scans[m];
                let cur = &island_facts[m];
                merged.has_unsupported_hook |=
                    scan.base.has_unsupported_hook || cur.has_unsupported_hook;
                merged.calls_supported_hook |=
                    scan.base.calls_supported_hook || cur.calls_supported_hook;
                merged.reads_context |= scan.base.reads_context || cur.reads_context;
                merged.provides_context |= scan.base.provides_context || cur.provides_context;
                merged.calls_error_or_suspense |=
                    scan.base.calls_error_or_suspense || cur.calls_error_or_suspense;
                merged.has_keyed_list |= scan.base.has_keyed_list || cur.has_keyed_list;
                merged.has_foreign_comp |= scan.base.has_foreign_comp || cur.has_foreign_comp;
                merged.has_unsafe_foreign |= scan.base.has_unsafe_foreign || cur.has_unsafe_foreign;
                local_hosts_sum = local_hosts_sum.saturating_add(scan.local_host_el_count);

                for c in scan_render_callees(scan, reg_sites) {
                    if !scc_set.contains(&c) {
                        external_callees.insert(c);
                    }
                }

                // Re-audit local foreign uses whenever direct foreign elements or callee foreign
                // returns/arg0-writes exist in `m`.
                if let (Some(Ok(func)), Some(interns)) =
                    (funcs.get(m), table.get(m).and_then(|it| it.jir.interns()))
                {
                    let audit = audit_foreign_uses_in_func(
                        func,
                        interns,
                        items,
                        scan,
                        reg_sites,
                        &island_facts,
                    );
                    if audit.saw_foreign {
                        merged.has_foreign_comp = true;
                    }
                    if audit.has_unsafe_foreign {
                        merged.has_unsafe_foreign = true;
                    }
                    per_member_foreign.insert(
                        m.clone(),
                        (
                            audit.has_unsafe_foreign,
                            audit.returns_foreign,
                            audit.writes_foreign_to_arg0,
                        ),
                    );
                }
            }

            let mut ext_hosts_sum = 0u32;
            for c in &external_callees {
                let Some(cf) = island_facts.get(c) else {
                    continue;
                };
                merged.has_unsupported_hook |= cf.has_unsupported_hook;
                merged.calls_supported_hook |= cf.calls_supported_hook;
                merged.reads_context |= cf.reads_context;
                merged.provides_context |= cf.provides_context;
                merged.calls_error_or_suspense |= cf.calls_error_or_suspense;
                merged.has_keyed_list |= cf.has_keyed_list;
                merged.has_foreign_comp |= cf.has_foreign_comp;
                merged.has_unsafe_foreign |= cf.has_unsafe_foreign;
                ext_hosts_sum = ext_hosts_sum.saturating_add(cf.host_el_count);
            }
            merged.host_el_count = local_hosts_sum
                .saturating_add(ext_hosts_sum)
                .min(MAX_HOST_EL_COUNT);

            for m in scc {
                let (m_unsafe, m_returns, m_writes_arg0) = per_member_foreign
                    .get(m)
                    .copied()
                    .unwrap_or((false, false, false));
                let mut next = merged.clone();
                next.has_unsafe_foreign |= m_unsafe;
                next.returns_foreign = island_facts[m].returns_foreign || m_returns;
                next.writes_foreign_to_arg0 =
                    island_facts[m].writes_foreign_to_arg0 || m_writes_arg0;
                if island_facts[m] != next {
                    island_facts.insert(m.clone(), next);
                    progress = true;
                }
            }
        }
        if !progress {
            break;
        }
    }

    (island_facts, local_scans, element_ctors)
}

fn scan_render_callees(
    scan: &LocalFuncScan,
    reg_sites: &[RegisteredComponentSite],
) -> BTreeSet<JsName> {
    let mut out = BTreeSet::new();
    for c in &scan.direct_callees {
        out.insert(c.clone());
    }
    for c in &scan.box_or_memo_closures {
        out.insert(c.clone());
    }
    for &idx in &scan.internal_comp_sites {
        out.insert(reg_sites[idx].comp_body.clone());
    }
    for c in &scan.indirect_callees {
        out.insert(c.clone());
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single pass per-function scan collecting hooks, elements, context, keyed lists, and render callees"
)]
fn scan_local_func(
    fn_name: &JsName,
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    runtime: &IslandRuntime,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    reg_sites: &[RegisteredComponentSite],
    reg_by_caller: &BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &BTreeMap<(JsName, RBlockId, usize), usize>,
) -> LocalFuncScan {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);

    let mut base = IslandFacts::default();
    let mut local_plugins = IslandPluginNeeds::default();
    let mut elements = Vec::new();
    let mut direct_callees = Vec::new();
    let mut box_or_memo_closures = Vec::new();
    let mut internal_comp_sites = Vec::new();
    let mut indirect_callees = Vec::new();
    let mut saw_vec_arr = false;
    let mut saw_jsx = false;

    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for (oi, op) in blk.all_ops().enumerate() {
            if let Some(method) = supported_hook_method(op, interns) {
                base.calls_supported_hook = true;
                match method {
                    "ux" => {
                        base.reads_context = true;
                        local_plugins.ctx = true;
                    }
                    "ur" | "uf" | "um" | "ue" | "ul" | "ui" => {
                        local_plugins.extra_hooks = true;
                    }
                    _ => {}
                }
                if method == "um" {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&factory_arg) = args.first() {
                            if let Some(cfn) =
                                resolve_callback_arg_fn(func, interns, &du.defs, items, factory_arg)
                            {
                                if !runtime.runtime_fns.contains(&cfn) {
                                    box_or_memo_closures.push(cfn);
                                }
                            }
                        }
                    }
                }
            } else if is_unsupported_hook_call(op, interns) {
                base.has_unsupported_hook = true;
            }

            if is_create_context_call(op, interns) {
                base.provides_context = true;
                local_plugins.ctx = true;
            }
            if is_error_or_suspense_op(op, interns) {
                base.calls_error_or_suspense = true;
            }
            if is_new_js_map_call(op, interns) {
                base.has_keyed_list = true;
            }

            if let Some(intr) = call_host_intrinsic(op, interns) {
                match intr {
                    HostIntrinsic::VecArr => {
                        saw_vec_arr = true;
                    }
                    HostIntrinsic::PropSet => {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if args.len() == 3
                                && static_str_peeled(func, interns, &du.defs, args[1]).as_deref()
                                    == Some("key")
                            {
                                base.has_keyed_list = true;
                            }
                        }
                    }
                    HostIntrinsic::BoxRef | HostIntrinsic::BoxMut => {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if let Some(&clos) = args.get(1) {
                                if let Some(cfn) =
                                    resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                {
                                    if !runtime.runtime_fns.contains(&cfn) {
                                        box_or_memo_closures.push(cfn);
                                    }
                                }
                            }
                        }
                    }
                    HostIntrinsic::Try => {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if let Some(&clos) = args.first() {
                                if let Some(cfn) =
                                    resolve_closure_fn_name(func.values[clos].ty, interns, items)
                                {
                                    if !runtime.runtime_fns.contains(&cfn) {
                                        box_or_memo_closures.push(cfn);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            // React element construction: direct React 19 ObjLit or jsx/jsxs/createElement.
            let mut visited = BTreeSet::new();
            if let Some(rel) = match_react_element_objlit(op, func, interns, &du.defs) {
                saw_jsx = true;
                if !is_null_or_undef_val(func, interns, &du.defs, rel.key) {
                    base.has_keyed_list = true;
                }
                let is_clone = is_element_clone_objlit(func, interns, &du.defs, rel);
                let kind = if is_clone {
                    ElementTypeKind::Fragment
                } else {
                    classify_element_type(
                        fn_name,
                        func,
                        interns,
                        &du.defs,
                        rel.tag_or_comp,
                        table,
                        funcs,
                        items,
                        reg_sites,
                        reg_by_caller,
                        reg_by_loc,
                        &mut visited,
                        0,
                    )
                };
                if !is_clone {
                    let ref_val = react_element_objlit_ref(op, func, interns, &du.defs);
                    inspect_element_plugins(
                        func,
                        interns,
                        &du,
                        table,
                        funcs,
                        items,
                        element_ctors,
                        kind,
                        rel.tag_or_comp,
                        Some(rel.props),
                        ref_val,
                        &mut local_plugins,
                    );
                }
                record_element_kind(&mut base, &mut internal_comp_sites, kind);
                elements.push(ElementSite {
                    block: bi,
                    op_idx: oi,
                    result: op.result,
                    props: Some(rel.props),
                    kind,
                    is_create_element: false,
                    inline_child_count: 0,
                });
            } else if let Some(jsx_kind) = match_jsx_call(op, interns) {
                saw_jsx = true;
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&el_type) = args.first() {
                        if !jsx_kind.is_create_element
                            && args
                                .get(2)
                                .is_some_and(|&k| !is_null_or_undef_val(func, interns, &du.defs, k))
                        {
                            base.has_keyed_list = true;
                        }
                        let kind = classify_element_type(
                            fn_name,
                            func,
                            interns,
                            &du.defs,
                            el_type,
                            table,
                            funcs,
                            items,
                            reg_sites,
                            reg_by_caller,
                            reg_by_loc,
                            &mut visited,
                            0,
                        );
                        let props_opt = args.get(1).copied();
                        inspect_element_plugins(
                            func,
                            interns,
                            &du,
                            table,
                            funcs,
                            items,
                            element_ctors,
                            kind,
                            el_type,
                            props_opt,
                            None,
                            &mut local_plugins,
                        );
                        record_element_kind(&mut base, &mut internal_comp_sites, kind);
                        elements.push(ElementSite {
                            block: bi,
                            op_idx: oi,
                            result: op.result,
                            props: props_opt,
                            kind,
                            is_create_element: jsx_kind.is_create_element,
                            inline_child_count: if jsx_kind.is_create_element {
                                args.len().saturating_sub(2)
                            } else {
                                0
                            },
                        });
                    }
                }
            } else if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(ctor) = interns.str(*link_name).and_then(|s| element_ctors.get(s)) {
                    saw_jsx = true;
                    if let Some(&el_type) = args.get(ctor.type_param) {
                        if ctor
                            .key_param
                            .and_then(|ki| args.get(ki))
                            .is_some_and(|&k| !is_null_or_undef_val(func, interns, &du.defs, k))
                        {
                            base.has_keyed_list = true;
                        }
                        let kind = classify_element_type(
                            fn_name,
                            func,
                            interns,
                            &du.defs,
                            el_type,
                            table,
                            funcs,
                            items,
                            reg_sites,
                            reg_by_caller,
                            reg_by_loc,
                            &mut visited,
                            0,
                        );
                        let props_opt = ctor.props_param.and_then(|pi| args.get(pi).copied());
                        inspect_element_plugins(
                            func,
                            interns,
                            &du,
                            table,
                            funcs,
                            items,
                            element_ctors,
                            kind,
                            el_type,
                            props_opt,
                            None,
                            &mut local_plugins,
                        );
                        record_element_kind(&mut base, &mut internal_comp_sites, kind);
                        elements.push(ElementSite {
                            block: bi,
                            op_idx: oi,
                            result: op.result,
                            props: props_opt,
                            kind,
                            is_create_element: false,
                            inline_child_count: 0,
                        });
                    }
                }
            }

            // Render-time direct & indirect call edges (skipping runtime internals & element ctors).
            if let OpKind::Call {
                callee, semantic, ..
            } = &op.kind
            {
                match callee {
                    RCallee::Direct { link_name, .. }
                        if matches!(semantic, CallSemantic::Ordinary) =>
                    {
                        if let Some(cname) = interns.str(*link_name) {
                            let target = JsName::new(cname.to_owned());
                            if !runtime.runtime_fns.contains(&target)
                                && !element_ctors.contains_key(&target)
                            {
                                direct_callees.push(target);
                            }
                        }
                    }
                    RCallee::Indirect { signature, .. } => {
                        if let Some(targets) = facts.graph.fn_pointer_targets.get(signature) {
                            for item_id in targets {
                                if let Some(names) = facts.graph.by_item.get(item_id) {
                                    for target in names {
                                        if !runtime.runtime_fns.contains(target) {
                                            indirect_callees.push(target.clone());
                                        }
                                    }
                                }
                            }
                        } else {
                            // Unbounded indirect call: fail closed on optional runtime plugins.
                            local_plugins = IslandPluginNeeds::all();
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    if saw_vec_arr && saw_jsx {
        base.has_keyed_list = true;
    }

    let local_host_el_count = base.host_el_count;
    LocalFuncScan {
        base,
        local_plugins,
        local_host_el_count,
        elements,
        direct_callees,
        box_or_memo_closures,
        internal_comp_sites,
        indirect_callees,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed per-element inspection of tag, ref, and props for optional runtime plugin slicing"
)]
fn inspect_element_plugins(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    kind: ElementTypeKind,
    tag_or_comp: ValueId,
    props_opt: Option<ValueId>,
    ref_val: Option<ValueId>,
    needs: &mut IslandPluginNeeds,
) {
    match kind {
        ElementTypeKind::HostTag => {
            if host_tag_may_be_svg(func, interns, &du.defs, tag_or_comp) {
                needs.svg = true;
            }
            if ref_val.is_some_and(|rv| !is_null_or_undef_val(func, interns, &du.defs, rv)) {
                needs.extra_hooks = true;
            }
            inspect_host_element_props(
                func,
                interns,
                du,
                table,
                funcs,
                element_ctors,
                props_opt,
                needs,
            );
        }
        ElementTypeKind::Provider => {
            needs.ctx = true;
        }
        ElementTypeKind::ForeignComp => {
            if !is_module_import_component(
                func,
                interns,
                &du.defs,
                tag_or_comp,
                table,
                funcs,
                items,
                0,
            ) {
                // Unknown/dynamic element type: fail closed on Context, SVG, and host props.
                needs.ctx = true;
                needs.svg = true;
                if ref_val.is_some_and(|rv| !is_null_or_undef_val(func, interns, &du.defs, rv)) {
                    needs.extra_hooks = true;
                }
                inspect_host_element_props(
                    func,
                    interns,
                    du,
                    table,
                    funcs,
                    element_ctors,
                    props_opt,
                    needs,
                );
            }
        }
        ElementTypeKind::ErrorOrSuspense => {
            *needs = IslandPluginNeeds::all();
        }
        ElementTypeKind::Fragment | ElementTypeKind::InternalComp(_) => {}
    }
}

fn react_element_objlit_ref(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
) -> Option<ValueId> {
    let OpKind::Call { args, .. } = &op.kind else {
        return None;
    };
    if args.len() != 10 {
        return None;
    }
    for pair in args.as_chunks::<2>().0 {
        if static_str_peeled(func, interns, defs, pair[0]).as_deref() == Some("ref") {
            return Some(pair[1]);
        }
    }
    None
}

fn host_tag_may_be_svg(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let mut stack = vec![val];
    let mut seen = BTreeSet::new();
    while let Some(v) = stack.pop() {
        let p = peel_value(func, interns, defs, v);
        if !seen.insert(p) {
            continue;
        }
        if seen.len() > 16 {
            return true;
        }
        if let Some(tag) = static_str_peeled(func, interns, defs, p) {
            if is_svg_tag(&tag) {
                return true;
            }
            continue;
        }
        if defs[p].is_none() {
            if let Some(incoming) = block_param_incoming_args(func, p) {
                if !incoming.is_empty() {
                    stack.extend(incoming);
                    continue;
                }
            }
        }
        // Dynamic/unknown host tag string: fail closed.
        return true;
    }
    false
}

fn is_svg_tag(tag: &str) -> bool {
    const SVG_TAGS: &[&str] = &[
        "svg",
        "animate",
        "animatemotion",
        "animatetransform",
        "circle",
        "clippath",
        "defs",
        "desc",
        "ellipse",
        "feblend",
        "fecolormatrix",
        "fecomponenttransfer",
        "fecomposite",
        "feconvolvematrix",
        "fediffuselighting",
        "fedisplacementmap",
        "fedistantlight",
        "fedropshadow",
        "feflood",
        "fefunca",
        "fefuncb",
        "fefuncg",
        "fefuncr",
        "fegaussianblur",
        "feimage",
        "femerge",
        "femergenode",
        "femorphology",
        "feoffset",
        "fepointlight",
        "fespecularlighting",
        "fespotlight",
        "fetile",
        "feturbulence",
        "filter",
        "foreignobject",
        "g",
        "image",
        "line",
        "lineargradient",
        "marker",
        "mask",
        "metadata",
        "mpath",
        "path",
        "pattern",
        "polygon",
        "polyline",
        "radialgradient",
        "rect",
        "set",
        "stop",
        "switch",
        "symbol",
        "text",
        "textpath",
        "tspan",
        "use",
        "view",
    ];
    SVG_TAGS.iter().any(|s| tag.eq_ignore_ascii_case(s))
}

fn is_bool_html_attr(key: &str) -> bool {
    const BOOL_ATTRS: &[&str] = &[
        "disabled",
        "checked",
        "selected",
        "readonly",
        "required",
        "multiple",
        "hidden",
        "open",
        "autofocus",
        "muted",
        "loop",
        "controls",
        "autoplay",
        "novalidate",
        "reversed",
        "inert",
        "default",
        "defer",
        "async",
        "ismap",
        "allowfullscreen",
        "playsinline",
        "formnovalidate",
        "itemscope",
        "nomodule",
        "disablepictureinpicture",
        "disableremoteplayback",
    ];
    BOOL_ATTRS.iter().any(|a| key.eq_ignore_ascii_case(a))
}

#[expect(
    clippy::too_many_arguments,
    reason = "checks whether a ForeignComp element type traces to a static module-imported extern component"
)]
fn is_module_import_component(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    depth: u8,
) -> bool {
    if depth >= 4 {
        return false;
    }
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    if let Some(desc) = decode_extern_desc(op, interns) {
        return matches!(
            desc.op,
            JsOp::Get {
                root: MemberRoot::Module(_),
                ..
            }
        );
    }
    if matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Once | HostIntrinsic::Init)
    ) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.first() {
                if let Some(init_fn) = resolve_closure_fn_name(func.values[clos].ty, interns, items)
                {
                    if let (Some(Ok(of)), Some(oi_int)) = (
                        funcs.get(&init_fn),
                        table.get(&init_fn).and_then(|it| it.jir.interns()),
                    ) {
                        if let Some(ret_v) = unique_return_value(of) {
                            let odu = build_defs_and_uses(of);
                            return is_module_import_component(
                                of,
                                oi_int,
                                &odu.defs,
                                ret_v,
                                table,
                                funcs,
                                items,
                                depth + 1,
                            );
                        }
                    }
                }
            }
        }
        return false;
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if args.is_empty() {
            if let Some(cname) = interns.str(*link_name) {
                let helper = JsName::new(cname.to_owned());
                if let (Some(Ok(hf)), Some(hi)) = (
                    funcs.get(&helper),
                    table.get(&helper).and_then(|it| it.jir.interns()),
                ) {
                    if let Some(ret_v) = unique_return_value(hf) {
                        let hdu = build_defs_and_uses(hf);
                        return is_module_import_component(
                            hf,
                            hi,
                            &hdu.defs,
                            ret_v,
                            table,
                            funcs,
                            items,
                            depth + 1,
                        );
                    }
                }
            }
        }
    }
    false
}

fn record_host_prop_key(key: &str, needs: &mut IslandPluginNeeds) {
    if key == "ref" {
        needs.extra_hooks = true;
    } else if key == "style" {
        needs.style = true;
    } else if is_bool_html_attr(key) {
        needs.bool_attr = true;
    }
}

/// Returns `true` iff `link_name` is a pure single-parameter identity wrapper (`fn(x) { return x }`)
/// such as an uninlined `JsObject::into_value` / newtype conversion helper.
fn is_identity_wrapper_fn(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    link_name: &str,
) -> bool {
    let Some(Ok(callee)) = funcs.get(link_name) else {
        return false;
    };
    let Some(c_interns) = table.get(link_name).and_then(|it| it.jir.interns()) else {
        return false;
    };
    let params = &callee.blocks[RBlockId(0)].params;
    if params.len() != 1 {
        return false;
    }
    let p0 = params[0];
    let c_du = build_defs_and_uses(callee);

    let mut stack = vec![RBlockId(0)];
    let mut seen = BTreeSet::from([RBlockId(0)]);
    let mut saw_return = false;

    while let Some(bi) = stack.pop() {
        if seen.len() > 16 {
            return false;
        }
        let blk = &callee.blocks[bi];
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Const(_)
                | OpKind::Aggregate { .. }
                | OpKind::Field { variant: None, .. }
                | OpKind::Drop { .. } => {}
                OpKind::Call { args, .. }
                    if args.len() == 1
                        && matches!(
                            call_host_intrinsic(op, c_interns),
                            Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                        ) => {}
                _ => return false,
            }
        }
        match &blk.term {
            RTerm::Goto(t) => {
                if seen.insert(t.block) {
                    stack.push(t.block);
                }
            }
            RTerm::Return(Some(rv)) => {
                if peel_value(callee, c_interns, &c_du.defs, *rv) != p0 {
                    return false;
                }
                saw_return = true;
            }
            RTerm::Unreachable => {}
            _ => return false,
        }
    }
    saw_return
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed host props traversal across ObjLit, memo slots, and identity wrappers"
)]
fn inspect_host_element_props(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    props_opt: Option<ValueId>,
    needs: &mut IslandPluginNeeds,
) {
    let Some(props_root) = props_opt else {
        return;
    };
    let mut stack = vec![props_root];
    let mut seen = BTreeSet::new();

    while let Some(v) = stack.pop() {
        let p = peel_value(func, interns, &du.defs, v);
        if !seen.insert(p) {
            continue;
        }
        if seen.len() > 16 {
            needs.fail_closed_dynamic_props();
            return;
        }
        let Some((bi, oi)) = du.defs[p] else {
            if let Some(incoming) = block_param_incoming_args(func, p) {
                if !incoming.is_empty() {
                    stack.extend(incoming);
                    continue;
                }
            }
            needs.fail_closed_dynamic_props();
            return;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            needs.fail_closed_dynamic_props();
            return;
        };
        match call_host_intrinsic(op, interns) {
            Some(HostIntrinsic::Null | HostIntrinsic::Undefined) => continue,
            Some(HostIntrinsic::SlotGet) => {
                let OpKind::Call { args, .. } = &op.kind else {
                    needs.fail_closed_dynamic_props();
                    return;
                };
                if args.len() == 2 && is_memo_cache_arr_val(func, interns, &du.defs, args[0]) {
                    if let Some(slot_idx) = const_u32_val(func, &interns.types, &du.defs, args[1]) {
                        let cache_base = peel_value(func, interns, &du.defs, args[0]);
                        let mut stored = Vec::new();
                        for blk in &func.blocks {
                            for sop in blk.all_ops() {
                                if call_host_intrinsic(sop, interns) == Some(HostIntrinsic::SlotSet)
                                {
                                    if let OpKind::Call { args: sa, .. } = &sop.kind {
                                        if sa.len() == 3
                                            && peel_value(func, interns, &du.defs, sa[0])
                                                == cache_base
                                            && const_u32_val(func, &interns.types, &du.defs, sa[1])
                                                == Some(slot_idx)
                                        {
                                            stored.push(sa[2]);
                                        }
                                    }
                                }
                            }
                        }
                        if !stored.is_empty() {
                            stack.extend(stored);
                            continue;
                        }
                    }
                }
                needs.fail_closed_dynamic_props();
                return;
            }
            Some(HostIntrinsic::ObjLit) => {
                let OpKind::Call { args, .. } = &op.kind else {
                    needs.fail_closed_dynamic_props();
                    return;
                };
                if args.len() % 2 != 0 {
                    needs.fail_closed_dynamic_props();
                    return;
                }
                for pair in args.as_chunks::<2>().0 {
                    let Some(key) = static_str_peeled(func, interns, &du.defs, pair[0]) else {
                        needs.fail_closed_dynamic_props();
                        return;
                    };
                    record_host_prop_key(&key, needs);
                }
                if !audit_host_props_objlit_uses(
                    func,
                    interns,
                    du,
                    table,
                    funcs,
                    element_ctors,
                    p,
                    needs,
                ) {
                    needs.fail_closed_dynamic_props();
                    return;
                }
            }
            _ => {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    args,
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if args.len() == 1
                        && interns
                            .str(*link_name)
                            .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
                    {
                        stack.push(args[0]);
                        continue;
                    }
                }
                needs.fail_closed_dynamic_props();
                return;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed audit of ObjLit props uses including pure identity wrappers"
)]
fn audit_host_props_objlit_uses(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    obj_val: ValueId,
    needs: &mut IslandPluginNeeds,
) -> bool {
    let mut stack = vec![obj_val];
    let mut seen = BTreeSet::from([obj_val]);

    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            let mut ok = true;
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => {
                        ok = false;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == v => {
                        ok = false;
                    }
                    term => {
                        term.for_each_target(|t| {
                            for (pos, &arg) in t.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                        if seen.insert(p) {
                                            stack.push(p);
                                        }
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !ok {
                return false;
            }
        }

        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            if is_host_element_props_consumer(op, func, interns, &du.defs, element_ctors, v) {
                continue;
            }
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Cast { .. } => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    let single = single_non_zst_field(&interns.types, func.values[r].ty)
                        .and_then(|(f, _)| fields.get(f as usize))
                        .is_some_and(|&fv| fv == v);
                    if !single {
                        return false;
                    }
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(&interns.types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field) =>
                {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                                if let Some(r) = op.result {
                                    if seen.insert(r) {
                                        stack.push(r);
                                    }
                                }
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3 && args[0] == v && args[2] != v =>
                            {
                                let Some(key) = static_str_peeled(func, interns, &du.defs, args[1])
                                else {
                                    return false;
                                };
                                record_host_prop_key(&key, needs);
                            }
                            HostIntrinsic::PropGet if args.len() == 2 && args[0] == v => {}
                            HostIntrinsic::SlotSet
                                if args.len() == 3
                                    && args[2] == v
                                    && is_memo_cache_arr_val(func, interns, &du.defs, args[0]) => {}
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => {}
                            _ => return false,
                        }
                    } else if is_object_is_call(op, interns) {
                        continue;
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 1
                        && args[0] == v
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
                        )
                    {
                        if let Some(r) = op.result {
                            if seen.insert(r) {
                                stack.push(r);
                            }
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

fn is_host_element_props_consumer(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    props_val: ValueId,
) -> bool {
    if let Some(rel) = match_react_element_objlit(op, func, interns, defs) {
        return rel.props == props_val;
    }
    if match_jsx_call(op, interns).is_some() {
        if let OpKind::Call { args, .. } = &op.kind {
            return args.get(1) == Some(&props_val) && args.first() != Some(&props_val);
        }
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(ctor) = interns.str(*link_name).and_then(|s| element_ctors.get(s)) {
            return ctor.props_param.and_then(|pi| args.get(pi)) == Some(&props_val);
        }
    }
    false
}

fn record_element_kind(
    base: &mut IslandFacts,
    internal_comp_sites: &mut Vec<usize>,
    kind: ElementTypeKind,
) {
    match kind {
        ElementTypeKind::HostTag => {
            base.host_el_count = base.host_el_count.saturating_add(1).min(MAX_HOST_EL_COUNT);
        }
        ElementTypeKind::Fragment => {}
        ElementTypeKind::Provider => {
            base.provides_context = true;
        }
        ElementTypeKind::ErrorOrSuspense => {
            base.calls_error_or_suspense = true;
        }
        ElementTypeKind::InternalComp(site_idx) => {
            internal_comp_sites.push(site_idx);
        }
        ElementTypeKind::ForeignComp => {
            base.has_foreign_comp = true;
        }
    }
}

struct JsxCallInfo {
    is_create_element: bool,
}

fn match_jsx_call(op: &Op, interns: &Interns) -> Option<JsxCallInfo> {
    if !is_jsx_element_creation_call(op, interns) {
        return None;
    }
    let desc = decode_extern_desc(op, interns)?;
    Some(JsxCallInfo {
        is_create_element: desc.name == "createElement",
    })
}

fn resolve_callback_arg_fn(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    items: &ItemIndex,
    val: ValueId,
) -> Option<JsName> {
    let peeled = peel_value(func, interns, defs, val);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    if matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Callback0 | HostIntrinsic::Callback1)
    ) {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&clos) = args.first() {
                return resolve_closure_fn_name(func.values[clos].ty, interns, items);
            }
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "classifies React element type values across phi merges, Once/Init cells, and helper getters"
)]
fn classify_element_type(
    fn_name: &JsName,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    reg_sites: &[RegisteredComponentSite],
    reg_by_caller: &BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &BTreeMap<(JsName, RBlockId, usize), usize>,
    visited: &mut BTreeSet<(JsName, ValueId)>,
    depth: u8,
) -> ElementTypeKind {
    if depth >= MAX_CLASSIFY_DEPTH {
        return ElementTypeKind::ForeignComp;
    }
    let peeled = peel_value(func, interns, defs, val);
    let visit_key = (fn_name.clone(), peeled);
    if !visited.insert(visit_key.clone()) {
        return ElementTypeKind::ForeignComp;
    }
    let res = (|| {
        if static_str_peeled(func, interns, defs, peeled).is_some()
            || is_string_tag_ty(&interns.types, func.values[peeled].ty)
        {
            return ElementTypeKind::HostTag;
        }

        let Some((bi, oi)) = defs[peeled] else {
            // Non-entry block parameter (phi merge): handles `ctx.Provider || ctx` cleanly.
            if let Some(incoming) = block_param_incoming_args(func, peeled) {
                return classify_phi_element_type(
                    fn_name,
                    func,
                    interns,
                    defs,
                    &incoming,
                    table,
                    funcs,
                    items,
                    reg_sites,
                    reg_by_caller,
                    reg_by_loc,
                    visited,
                    depth,
                );
            }
            return ElementTypeKind::ForeignComp;
        };

        if let Some(&site_idx) = reg_by_loc.get(&(fn_name.clone(), bi, oi)) {
            return if reg_sites[site_idx].force_react {
                ElementTypeKind::ForeignComp
            } else {
                ElementTypeKind::InternalComp(site_idx)
            };
        }

        let Some(op) = func.blocks[bi].op(oi) else {
            return ElementTypeKind::ForeignComp;
        };

        if let Some(intr) = call_host_intrinsic(op, interns) {
            match intr {
                HostIntrinsic::PropGet => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if args.len() == 2
                            && static_str_peeled(func, interns, defs, args[1]).as_deref()
                                == Some("Provider")
                        {
                            return ElementTypeKind::Provider;
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                HostIntrinsic::Once | HostIntrinsic::Init => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if let Some(&clos) = args.first() {
                            if let Some(init_fn) =
                                resolve_closure_fn_name(func.values[clos].ty, interns, items)
                            {
                                if let Some(indices) = reg_by_caller.get(&init_fn) {
                                    if let Some(&site_idx) = indices.first() {
                                        return if reg_sites[site_idx].force_react {
                                            ElementTypeKind::ForeignComp
                                        } else {
                                            ElementTypeKind::InternalComp(site_idx)
                                        };
                                    }
                                }
                                return classify_helper_return_element_type(
                                    &init_fn,
                                    table,
                                    funcs,
                                    items,
                                    reg_sites,
                                    reg_by_caller,
                                    reg_by_loc,
                                    visited,
                                    depth + 1,
                                );
                            }
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                HostIntrinsic::SlotGet => {
                    if let OpKind::Call { args, .. } = &op.kind {
                        if args.len() == 2 {
                            if let Some(slot_idx) =
                                const_u32_val(func, &interns.types, defs, args[1])
                            {
                                let cache_base = peel_value(func, interns, defs, args[0]);
                                let mut stored_vals = Vec::new();
                                for blk in &func.blocks {
                                    for sop in blk.all_ops() {
                                        if call_host_intrinsic(sop, interns)
                                            == Some(HostIntrinsic::SlotSet)
                                        {
                                            if let OpKind::Call { args: sa, .. } = &sop.kind {
                                                if sa.len() == 3
                                                    && peel_value(func, interns, defs, sa[0])
                                                        == cache_base
                                                    && const_u32_val(
                                                        func,
                                                        &interns.types,
                                                        defs,
                                                        sa[1],
                                                    ) == Some(slot_idx)
                                                {
                                                    stored_vals.push(sa[2]);
                                                }
                                            }
                                        }
                                    }
                                }
                                if !stored_vals.is_empty() {
                                    return classify_phi_element_type(
                                        fn_name,
                                        func,
                                        interns,
                                        defs,
                                        &stored_vals,
                                        table,
                                        funcs,
                                        items,
                                        reg_sites,
                                        reg_by_caller,
                                        reg_by_loc,
                                        visited,
                                        depth,
                                    );
                                }
                            }
                        }
                    }
                    return ElementTypeKind::ForeignComp;
                }
                _ => {}
            }
        }

        if let Some(desc) = decode_extern_desc(op, interns) {
            match &desc.op {
                JsOp::Get {
                    root: MemberRoot::Module(spec),
                    ..
                } => {
                    if matches!(
                        spec.as_str(),
                        "react/jsx-runtime" | "react/jsx-dev-runtime" | "react"
                    ) && desc.name == "Fragment"
                    {
                        return ElementTypeKind::Fragment;
                    }
                    if spec.as_str() == "react"
                        && matches!(desc.name.as_str(), "Suspense" | "Component")
                    {
                        return ElementTypeKind::ErrorOrSuspense;
                    }
                    return ElementTypeKind::ForeignComp;
                }
                JsOp::Get {
                    root: MemberRoot::Argument,
                    ..
                } if desc.name == "Provider" => {
                    return ElementTypeKind::Provider;
                }
                JsOp::Call {
                    root: BindingRoot::Module(spec),
                    ..
                } if spec.as_str() == "react" && desc.name == "createContext" => {
                    return ElementTypeKind::Provider;
                }
                _ => return ElementTypeKind::ForeignComp,
            }
        }

        if is_error_or_suspense_op(op, interns) {
            return ElementTypeKind::ErrorOrSuspense;
        }

        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if let Some(cname) = interns.str(*link_name) {
                let callee_name = JsName::new(cname.to_owned());
                return classify_helper_return_element_type(
                    &callee_name,
                    table,
                    funcs,
                    items,
                    reg_sites,
                    reg_by_caller,
                    reg_by_loc,
                    visited,
                    depth + 1,
                );
            }
        }

        ElementTypeKind::ForeignComp
    })();
    visited.remove(&visit_key);
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "merges element type classifications across incoming phi arguments including ctx.Provider || ctx"
)]
fn classify_phi_element_type(
    fn_name: &JsName,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    incoming: &[ValueId],
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    reg_sites: &[RegisteredComponentSite],
    reg_by_caller: &BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &BTreeMap<(JsName, RBlockId, usize), usize>,
    visited: &mut BTreeSet<(JsName, ValueId)>,
    depth: u8,
) -> ElementTypeKind {
    if incoming.is_empty() {
        return ElementTypeKind::ForeignComp;
    }

    // Recognize `let provider = ctx.Provider; if provider == null || undef { ctx } else { provider }`.
    let mut provider_bases: BTreeSet<ValueId> = BTreeSet::new();
    for &arg in incoming {
        if let Some(base) = provider_prop_get_base(func, interns, defs, arg) {
            provider_bases.insert(base);
        }
    }
    if !provider_bases.is_empty() {
        let all_match = incoming.iter().all(|&arg| {
            provider_prop_get_base(func, interns, defs, arg).is_some()
                || provider_bases.contains(&peel_value(func, interns, defs, arg))
        });
        if all_match {
            return ElementTypeKind::Provider;
        }
    }

    let mut kinds = Vec::with_capacity(incoming.len());
    for &arg in incoming {
        kinds.push(classify_element_type(
            fn_name,
            func,
            interns,
            defs,
            arg,
            table,
            funcs,
            items,
            reg_sites,
            reg_by_caller,
            reg_by_loc,
            visited,
            depth + 1,
        ));
    }
    if kinds.contains(&ElementTypeKind::ErrorOrSuspense) {
        return ElementTypeKind::ErrorOrSuspense;
    }
    let first = kinds[0];
    if kinds.iter().all(|&k| k == first) {
        first
    } else {
        ElementTypeKind::ForeignComp
    }
}

fn provider_prop_get_base(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> Option<ValueId> {
    let peeled = peel_value(func, interns, defs, val);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::PropGet) {
        if let OpKind::Call { args, .. } = &op.kind {
            if args.len() == 2
                && static_str_peeled(func, interns, defs, args[1]).as_deref() == Some("Provider")
            {
                return Some(peel_value(func, interns, defs, args[0]));
            }
        }
    }
    if is_js_arg_prop_get(op, interns, "Provider") {
        if let OpKind::Call { args, .. } = &op.kind {
            if let Some(&base) = args.first() {
                return Some(peel_value(func, interns, defs, base));
            }
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "inspects a helper or Once closure body to classify its returned React element type"
)]
fn classify_helper_return_element_type(
    callee_name: &JsName,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
    reg_sites: &[RegisteredComponentSite],
    reg_by_caller: &BTreeMap<JsName, Vec<usize>>,
    reg_by_loc: &BTreeMap<(JsName, RBlockId, usize), usize>,
    visited: &mut BTreeSet<(JsName, ValueId)>,
    depth: u8,
) -> ElementTypeKind {
    let (Some(Ok(cf)), Some(ci)) = (
        funcs.get(callee_name),
        table.get(callee_name).and_then(|it| it.jir.interns()),
    ) else {
        return ElementTypeKind::ForeignComp;
    };
    for blk in &cf.blocks {
        for op in blk.all_ops() {
            if is_error_or_suspense_op(op, ci) {
                return ElementTypeKind::ErrorOrSuspense;
            }
        }
    }
    let Some(ret_v) = unique_return_value(cf) else {
        return ElementTypeKind::ForeignComp;
    };
    let cdu = build_defs_and_uses(cf);
    classify_element_type(
        callee_name,
        cf,
        ci,
        &cdu.defs,
        ret_v,
        table,
        funcs,
        items,
        reg_sites,
        reg_by_caller,
        reg_by_loc,
        visited,
        depth,
    )
}

fn block_param_incoming_args(func: &Func, v: ValueId) -> Option<Vec<ValueId>> {
    for (bi, blk) in func.blocks.iter_enumerated() {
        if bi == RBlockId(0) {
            continue;
        }
        let Some(pos) = blk.params.iter().position(|&p| p == v) else {
            continue;
        };
        let mut incoming = Vec::new();
        for pblk in &func.blocks {
            pblk.term.for_each_target(|t| {
                if t.block == bi {
                    if let Some(&arg) = t.args.get(pos) {
                        incoming.push(arg);
                    }
                }
            });
        }
        return Some(incoming);
    }
    None
}

// =================================================================================================
// Foreign Element Portal-Safety Audit
// =================================================================================================

struct ForeignAuditResult {
    saw_foreign: bool,
    has_unsafe_foreign: bool,
    returns_foreign: bool,
    writes_foreign_to_arg0: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "iterative forward dataflow verifying every foreign element use is portal-safe"
)]
fn audit_foreign_uses_in_func(
    func: &Func,
    interns: &Interns,
    items: &ItemIndex,
    scan: &LocalFuncScan,
    reg_sites: &[RegisteredComponentSite],
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> ForeignAuditResult {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);

    let mut foreign_vals: BTreeSet<ValueId> = BTreeSet::new();
    let mut foreign_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut saw_foreign = false;
    let mut has_unsafe_foreign = false;

    // Seed from direct ForeignComp elements and non-DomChild-capable InternalComp elements with
    // foreign descendants.
    for el in &scan.elements {
        let treat_as_foreign = match el.kind {
            ElementTypeKind::ForeignComp => true,
            ElementTypeKind::InternalComp(site_idx) => {
                let comp_body = &reg_sites[site_idx].comp_body;
                island_facts
                    .get(comp_body)
                    .is_some_and(|cf| cf.has_foreign_comp)
            }
            _ => false,
        };
        if treat_as_foreign {
            saw_foreign = true;
            if let Some(res) = el.result {
                foreign_vals.insert(res);
            }
        }
    }

    // Seed from callees returning foreign values or writing foreign values into arg0 (&mut Vec).
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            if call_host_intrinsic(op, interns) == Some(HostIntrinsic::BoxRef) {
                if let OpKind::Call { args, .. } = &op.kind {
                    if let Some(&clos) = args.get(1) {
                        if let Some(cfn) =
                            resolve_closure_fn_name(func.values[clos].ty, interns, items)
                        {
                            if island_facts.get(&cfn).is_some_and(|cf| cf.returns_foreign) {
                                saw_foreign = true;
                                if let Some(res) = op.result {
                                    foreign_vals.insert(res);
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(cname) = interns.str(*link_name) {
                    if let Some(cf) = island_facts.get(cname) {
                        if cf.returns_foreign {
                            saw_foreign = true;
                            if let Some(res) = op.result {
                                foreign_vals.insert(res);
                            }
                        }
                        if cf.writes_foreign_to_arg0 {
                            if let Some(&a0) = args.first() {
                                saw_foreign = true;
                                if let Some(cell) = trace_mut_vec_cell(func, interns, &du.defs, a0)
                                {
                                    foreign_cells.insert(cell);
                                } else if func.blocks[RBlockId(0)].params.first().copied()
                                    == Some(peel_value(func, interns, &du.defs, a0))
                                {
                                    // Propagated to outer caller via writes_foreign_to_arg0 below.
                                    foreign_vals.insert(a0);
                                } else {
                                    has_unsafe_foreign = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !saw_foreign {
        return ForeignAuditResult {
            saw_foreign: false,
            has_unsafe_foreign: false,
            returns_foreign: false,
            writes_foreign_to_arg0: false,
        };
    }

    // Index HostTag element ops and props values in `func`.
    let mut host_tag_by_loc: BTreeMap<(RBlockId, usize), &ElementSite> = BTreeMap::new();
    for el in &scan.elements {
        if el.kind == ElementTypeKind::HostTag {
            host_tag_by_loc.insert((el.block, el.op_idx), el);
        }
    }

    let mut work_vals: Vec<ValueId> = foreign_vals.iter().copied().collect();
    let mut work_cells: Vec<CellId> = foreign_cells.iter().copied().collect();
    let mut returns_foreign = false;
    let mut writes_foreign_to_arg0 = false;
    let entry_p0 = func.blocks[RBlockId(0)].params.first().copied();

    // Precompute cell loads and borrows for quick lookup when a Cell becomes foreign-tainted.
    let mut cell_readers: BTreeMap<CellId, Vec<ValueId>> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::CellLoad(cell) => {
                    if let Some(res) = op.result {
                        cell_readers.entry(*cell).or_default().push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    if let Some(res) = op.result {
                        cell_readers.entry(*cell).or_default().push(res);
                    }
                }
                _ => {}
            }
        }
    }

    let enqueue_val = |v: ValueId, set: &mut BTreeSet<ValueId>, work: &mut Vec<ValueId>| {
        if set.insert(v) {
            work.push(v);
        }
    };
    let enqueue_cell = |c: CellId, cells: &mut BTreeSet<CellId>, work_c: &mut Vec<CellId>| {
        if cells.insert(c) {
            work_c.push(c);
        }
    };

    while !work_vals.is_empty() || !work_cells.is_empty() {
        while let Some(cell) = work_cells.pop() {
            if let Some(readers) = cell_readers.get(&cell) {
                for &rv in readers {
                    enqueue_val(rv, &mut foreign_vals, &mut work_vals);
                }
            }
        }
        let Some(v) = work_vals.pop() else {
            continue;
        };

        // Check terminator uses of `v`.
        if du.term_uses[v] {
            for (bi, blk) in func.blocks.iter_enumerated() {
                if !doms.is_reachable(bi) {
                    continue;
                }
                match &blk.term {
                    RTerm::Return(Some(rv)) if *rv == v => {
                        returns_foreign = true;
                    }
                    RTerm::Goto(t) => {
                        for (pos, &arg) in t.args.iter().enumerate() {
                            if arg == v {
                                if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                    enqueue_val(p, &mut foreign_vals, &mut work_vals);
                                }
                            }
                        }
                    }
                    RTerm::Switch {
                        scrut,
                        cases,
                        default,
                        ..
                    } => {
                        if *scrut == v {
                            has_unsafe_foreign = true;
                        }
                        for c in cases {
                            for (pos, &arg) in c.target.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[c.target.block].params.get(pos) {
                                        enqueue_val(p, &mut foreign_vals, &mut work_vals);
                                    }
                                }
                            }
                        }
                        for (pos, &arg) in default.args.iter().enumerate() {
                            if arg == v {
                                if let Some(&p) = func.blocks[default.block].params.get(pos) {
                                    enqueue_val(p, &mut foreign_vals, &mut work_vals);
                                }
                            }
                        }
                    }
                    RTerm::Invoke { normal, unwind, .. } => {
                        for t in [normal, unwind] {
                            for (pos, &arg) in t.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                        enqueue_val(p, &mut foreign_vals, &mut work_vals);
                                    }
                                }
                            }
                        }
                    }
                    RTerm::Throw(Some(tv)) if *tv == v => {
                        has_unsafe_foreign = true;
                    }
                    _ => {}
                }
            }
        }

        // Check op uses of `v`.
        for &(ubi, uoi) in &du.uses[v] {
            if !doms.is_reachable(ubi) {
                continue;
            }
            let Some(op) = func.blocks[ubi].op(uoi) else {
                has_unsafe_foreign = true;
                continue;
            };
            match &op.kind {
                OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Deref(_)
                | OpKind::Field { .. }
                | OpKind::Aggregate { .. } => {
                    if let Some(res) = op.result {
                        enqueue_val(res, &mut foreign_vals, &mut work_vals);
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::CellStore { cell, v: stored } if *stored == v => {
                    enqueue_cell(*cell, &mut foreign_cells, &mut work_cells);
                }
                OpKind::Call { args, semantic, .. } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read | HostIntrinsic::VecArr => {
                                if let Some(res) = op.result {
                                    enqueue_val(res, &mut foreign_vals, &mut work_vals);
                                }
                            }
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => {}
                            HostIntrinsic::RawToJs => {
                                if let Some(res) = op.result {
                                    if !is_used_only_in_memo_cache_stores(func, interns, &du, res) {
                                        has_unsafe_foreign = true;
                                    }
                                }
                            }
                            HostIntrinsic::SlotSet => {
                                // Storing into a `c(N)` cache slot or a `keyed.rs` `Map.get`
                                // entry array is benign.
                                if args.len() != 3
                                    || args[2] != v
                                    || (!is_memo_cache_arr_val(func, interns, &du.defs, args[0])
                                        && !is_map_get_entry_val(func, interns, &du.defs, args[0]))
                                {
                                    has_unsafe_foreign = true;
                                }
                            }
                            HostIntrinsic::PropSet => {
                                // `set_fresh_element_key`: setting `"key"` on the foreign element.
                                if args.len() == 3
                                    && args[0] == v
                                    && args[2] != v
                                    && static_str_peeled(func, interns, &du.defs, args[1])
                                        .as_deref()
                                        == Some("key")
                                {
                                    continue;
                                }
                                // `props.children = v`: safe iff `props` flows solely to HostTag.
                                if args.len() == 3
                                    && args[2] == v
                                    && args[0] != v
                                    && static_str_peeled(func, interns, &du.defs, args[1])
                                        .as_deref()
                                        == Some("children")
                                    && is_props_used_only_by_host_tag(
                                        func,
                                        interns,
                                        &du,
                                        &host_tag_by_loc,
                                        args[0],
                                    )
                                {
                                    continue;
                                }
                                has_unsafe_foreign = true;
                            }
                            HostIntrinsic::ArrLit => {
                                if args.len() == 1 {
                                    if let Some(res) = op.result {
                                        enqueue_val(res, &mut foreign_vals, &mut work_vals);
                                    }
                                } else if op.result.is_some_and(|res| {
                                    is_used_only_in_map_set_value(func, interns, &du, res)
                                }) {
                                    // `keyed.rs` per-key cache entry tuple `[dep0, ..., el]`.
                                    continue;
                                } else {
                                    has_unsafe_foreign = true;
                                }
                            }
                            HostIntrinsic::ObjLit => {
                                // Must be a `props` literal where `v` is ONLY the `"children"` value
                                // and `props` flows solely into a `HostTag` element.
                                let sole_children =
                                    is_objlit_sole_children_val(func, interns, &du.defs, args, v);
                                if sole_children
                                    && op.result.is_some_and(|props_res| {
                                        is_props_used_only_by_host_tag(
                                            func,
                                            interns,
                                            &du,
                                            &host_tag_by_loc,
                                            props_res,
                                        )
                                    })
                                {
                                    continue;
                                }
                                has_unsafe_foreign = true;
                            }
                            _ => {
                                has_unsafe_foreign = true;
                            }
                        }
                        continue;
                    }

                    // `createElement(host_tag, props, v)` with sole child `v`.
                    if let Some(el) = host_tag_by_loc.get(&(ubi, uoi)) {
                        if el.is_create_element
                            && el.inline_child_count == 1
                            && args.get(2) == Some(&v)
                            && args[0] != v
                            && args.get(1) != Some(&v)
                        {
                            continue;
                        }
                    }

                    // `JsArray::push(arr, elem)`
                    if js_arg_method_name(op, interns).as_deref() == Some("push") && args.len() == 2
                    {
                        if args[1] == v {
                            let arr_root = peel_value(func, interns, &du.defs, args[0]);
                            if entry_p0 == Some(arr_root) {
                                writes_foreign_to_arg0 = true;
                            } else {
                                enqueue_val(args[0], &mut foreign_vals, &mut work_vals);
                            }
                            continue;
                        }
                        if args[0] == v {
                            continue;
                        }
                    }

                    // `Vec::push(&mut vec, elem)` (standard op or ordinary Vec push call).
                    let is_vec_push = matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::VecPush
                                | StandardOperation::VecPushMut
                                | StandardOperation::NativeVecPush
                                | StandardOperation::NativeVecPushMut
                        )
                    ) || (matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 2
                        && is_mut_ref_to_vec(&interns.types, func.values[args[0]].ty));

                    if is_vec_push && args.len() == 2 {
                        if args[1] == v {
                            if let Some(cell) = trace_mut_vec_cell(func, interns, &du.defs, args[0])
                            {
                                enqueue_cell(cell, &mut foreign_cells, &mut work_cells);
                                continue;
                            }
                            if entry_p0 == Some(peel_value(func, interns, &du.defs, args[0])) {
                                writes_foreign_to_arg0 = true;
                                continue;
                            }
                        } else if args[0] == v {
                            continue;
                        }
                    }

                    // Non-escaping Vec capacity/reserve helpers on a tainted `&mut Vec` / `&Vec`.
                    if matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::NativeVecReserve
                                | StandardOperation::NativeVecReserveExact
                                | StandardOperation::NativeVecShrinkTo
                                | StandardOperation::NativeVecGrowOne
                                | StandardOperation::NativeVecCapacity
                        )
                    ) && args.first() == Some(&v)
                    {
                        continue;
                    }

                    // `Object.is` comparison from memo cache checks is benign.
                    if is_object_is_call(op, interns) {
                        continue;
                    }

                    has_unsafe_foreign = true;
                }
                _ => {
                    has_unsafe_foreign = true;
                }
            }
        }
    }

    ForeignAuditResult {
        saw_foreign,
        has_unsafe_foreign,
        returns_foreign,
        writes_foreign_to_arg0,
    }
}

fn is_mut_ref_to_vec(types: &TypeTable, ty: TypeId) -> bool {
    let Some(pt) = types.pointee(types.peeled(ty)) else {
        return false;
    };
    types
        .get(types.peeled(pt))
        .is_some_and(|d| d.candidate() == RepresentationCandidate::Vec)
}

fn trace_mut_vec_cell(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> Option<CellId> {
    let mut cur = val;
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[cur] else {
            cur = unique_block_param_arg(func, cur)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::BorrowView {
                root: Root::Cell(cell),
                ..
            }
            | OpKind::RawView {
                root: Root::Cell(cell),
                ..
            } => return Some(*cell),
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => cur = *s,
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                cur = *base;
            }
            _ => return None,
        }
    }
    None
}

fn is_memo_cache_arr_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    func.blocks[bi]
        .op(oi)
        .is_some_and(|op| is_memo_cache_alloc(op, interns).is_some())
}

fn is_map_get_entry_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, val);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    func.blocks[bi]
        .op(oi)
        .is_some_and(|op| js_arg_method_name(op, interns).as_deref() == Some("get"))
}

fn is_used_only_in_memo_cache_stores(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::from([root]);
    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            return false;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call { args, .. }
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::SlotSet)
                        && args.len() == 3
                        && args[2] == v
                        && is_memo_cache_arr_val(func, interns, &du.defs, args[0]) => {}
                OpKind::Call { .. }
                    if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ArrLit)
                        && op.result.is_some_and(|r| {
                            is_used_only_in_map_set_value(func, interns, du, r)
                        }) => {}
                _ => return false,
            }
        }
    }
    true
}

fn is_used_only_in_map_set_value(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::from([root]);
    let mut saw_map_set = false;
    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            return false;
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call { args, .. }
                    if js_arg_method_name(op, interns).as_deref() == Some("set")
                        && args.len() == 3
                        && args[2] == v =>
                {
                    saw_map_set = true;
                }
                _ => return false,
            }
        }
    }
    saw_map_set
}

fn is_objlit_sole_children_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    args: &[ValueId],
    v: ValueId,
) -> bool {
    if args.len() % 2 != 0 {
        return false;
    }
    let mut found_in_children = false;
    for pair in args.as_chunks::<2>().0 {
        if pair[0] == v {
            return false;
        }
        if pair[1] == v {
            let Some(k) = static_str_peeled(func, interns, defs, pair[0]) else {
                return false;
            };
            if k != "children" {
                return false;
            }
            found_in_children = true;
        }
    }
    found_in_children
}

fn is_props_used_only_by_host_tag(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    host_tag_by_loc: &BTreeMap<(RBlockId, usize), &ElementSite>,
    props_val: ValueId,
) -> bool {
    let mut stack = vec![props_val];
    let mut seen = BTreeSet::from([props_val]);
    let mut saw_host_consumer = false;

    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            // Allow single-target Goto/Switch/Invoke forwarding into a block param.
            let mut ok = true;
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) | RTerm::Throw(Some(rv)) if *rv == v => {
                        ok = false;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == v => {
                        ok = false;
                    }
                    term => {
                        term.for_each_target(|t| {
                            for (pos, &arg) in t.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                        if seen.insert(p) {
                                            stack.push(p);
                                        }
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !ok {
                return false;
            }
        }
        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            if let Some(el) = host_tag_by_loc.get(&(bi, oi)) {
                if el.props == Some(v) && (!el.is_create_element || el.inline_child_count == 0) {
                    saw_host_consumer = true;
                    continue;
                }
                return false;
            }
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Cast { .. } => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    let single = single_non_zst_field(&interns.types, func.values[r].ty)
                        .and_then(|(f, _)| fields.get(f as usize))
                        .is_some_and(|&fv| fv == v);
                    if !single {
                        return false;
                    }
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(&interns.types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field) =>
                {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call { args, .. } => match call_host_intrinsic(op, interns) {
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                        if let Some(r) = op.result {
                            if seen.insert(r) {
                                stack.push(r);
                            }
                        }
                    }
                    Some(HostIntrinsic::PropSet) if args.len() == 3 && args[0] == v => {
                        // Setting non-children attributes on the same host element props object.
                        if args[2] == v {
                            return false;
                        }
                    }
                    Some(HostIntrinsic::SlotSet)
                        if args.len() == 3
                            && args[2] == v
                            && is_memo_cache_arr_val(func, interns, &du.defs, args[0]) => {}
                    Some(
                        HostIntrinsic::StrictEq
                        | HostIntrinsic::IsUndefined
                        | HostIntrinsic::IsNull,
                    ) => {}
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
    saw_host_consumer
}

fn is_object_is_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Global | BindingRoot::ExplicitGlobal,
            ..
        } if desc.name == "Object.is"
    )
}

// =================================================================================================
// Root & DomChild Classification
// =================================================================================================

fn classify_roots_with_reasons(
    root_sites: &[RootCallSite],
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> (
    BTreeMap<JsName, IslandMode>,
    BTreeMap<JsName, Option<ReactRendererReason>>,
) {
    let mut decisions = BTreeMap::new();
    let mut reasons = BTreeMap::new();
    for site in root_sites {
        if site.request == DispatchRequest::ForceReact {
            decisions.insert(site.body_name.clone(), IslandMode::VdomOnly);
            reasons.insert(
                site.body_name.clone(),
                Some(ReactRendererReason::ForcedReactAttr),
            );
            continue;
        }
        if decisions.contains_key(&site.body_name) {
            continue;
        }
        let (mode, reason) = match island_facts.get(&site.body_name) {
            None => (
                IslandMode::VdomOnly,
                Some(ReactRendererReason::MissingAnalysisFacts),
            ),
            Some(f) => classify_root_facts_with_reason(f),
        };
        decisions.insert(site.body_name.clone(), mode);
        reasons.insert(site.body_name.clone(), reason);
    }
    (decisions, reasons)
}

fn classify_root_facts_with_reason(f: &IslandFacts) -> (IslandMode, Option<ReactRendererReason>) {
    if f.has_unsupported_hook {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnsupportedHook),
        );
    }
    if f.calls_error_or_suspense {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::ErrorOrSuspense),
        );
    }
    if f.has_unsafe_foreign {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnsafeForeignComponent),
        );
    }
    if f.returns_foreign {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::ReturnsForeignComponent),
        );
    }
    if f.writes_foreign_to_arg0 {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::WritesForeignToProps),
        );
    }
    if f.reads_context && !f.provides_context {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::UnprovidedContext),
        );
    }
    if f.host_el_count == 0 {
        return (
            IslandMode::VdomOnly,
            Some(ReactRendererReason::NoHostElements),
        );
    }
    if f.has_foreign_comp {
        if f.has_keyed_list || f.host_el_count >= 3 {
            (
                IslandMode::HybridDom,
                Some(ReactRendererReason::ContainsForeignComponent),
            )
        } else {
            (
                IslandMode::VdomOnly,
                Some(ReactRendererReason::SmallForeignIsland),
            )
        }
    } else {
        (IslandMode::PureDom, None)
    }
}

fn dom_child_fallback_reason(
    site: &RegisteredComponentSite,
    root_modes: &BTreeMap<JsName, IslandMode>,
    reachable_by_root: &BTreeMap<JsName, BTreeSet<JsName>>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> ReactRendererReason {
    if site.force_react {
        return ReactRendererReason::ForcedReactAttr;
    }
    let Some(cf) = island_facts.get(&site.comp_body) else {
        return ReactRendererReason::MissingAnalysisFacts;
    };
    if cf.has_unsupported_hook {
        return ReactRendererReason::UnsupportedHook;
    }
    if cf.calls_error_or_suspense {
        return ReactRendererReason::ErrorOrSuspense;
    }
    if cf.has_foreign_comp {
        return ReactRendererReason::ContainsForeignComponent;
    }
    let mut reached_by_island = false;
    let mut all_reaching_provide_ctx = true;
    for (root_body, reach) in reachable_by_root {
        if !reach.contains(&site.comp_body) {
            continue;
        }
        if matches!(
            root_modes.get(root_body),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            reached_by_island = true;
        }
        if !island_facts
            .get(root_body)
            .is_some_and(|rf| rf.provides_context)
        {
            all_reaching_provide_ctx = false;
        }
    }
    if !reached_by_island {
        return ReactRendererReason::NotReachedByDomIsland;
    }
    if cf.reads_context && !cf.provides_context && !all_reaching_provide_ctx {
        return ReactRendererReason::UnprovidedContext;
    }
    ReactRendererReason::NotReachedByDomIsland
}

pub(super) fn component_display_name(
    table: &BTreeMap<JsName, LinkItem>,
    fn_name: &JsName,
) -> String {
    if let Some(item) = table.get(fn_name) {
        if let Some(fixed) = item.linkage.fixed_name_str() {
            return mires_marker_abi::export::parse_default_export(fixed)
                .unwrap_or(fixed)
                .to_owned();
        }
        if !item.debug_path.is_empty() {
            return item.debug_path.clone();
        }
    }
    fn_name.as_str().to_owned()
}

#[expect(
    clippy::too_many_arguments,
    reason = "assembles final deterministic ReactArtifactReport from island decisions and per-pass memo stats"
)]
fn build_island_report(
    table: &BTreeMap<JsName, LinkItem>,
    runtime: &IslandRuntime,
    active_live: &BTreeSet<JsName>,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    root_reasons: &BTreeMap<JsName, Option<ReactRendererReason>>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
    reachable_by_root: &BTreeMap<JsName, BTreeSet<JsName>>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
    final_direct_island_fns: &BTreeSet<JsName>,
    templates_by_fn: &BTreeMap<JsName, u32>,
    templates_synthesized: u32,
    final_plugins: IslandPluginNeeds,
    pass_stats: &super::ReactMemoPassStats,
) -> ReactArtifactReport {
    let reg_bodies: BTreeSet<&JsName> = reg_sites.iter().map(|s| &s.comp_body).collect();
    let mut components: Vec<ReactComponentReport> = Vec::new();
    let mut seen_roots: BTreeSet<(JsName, JsName)> = BTreeSet::new();

    for site in root_sites {
        if !active_live.contains(&site.caller) {
            continue;
        }
        if !seen_roots.insert((site.caller.clone(), site.body_name.clone())) {
            continue;
        }
        let mode = root_modes
            .get(&site.body_name)
            .copied()
            .unwrap_or(IslandMode::VdomOnly);
        let renderer = match mode {
            IslandMode::PureDom => ReactRenderer::DirectDom,
            IslandMode::HybridDom => ReactRenderer::HybridDom,
            IslandMode::VdomOnly => ReactRenderer::ReactVdom,
        };
        let reason = root_reasons.get(&site.body_name).copied().flatten();
        let own_fns: Vec<&JsName> = reachable_by_root
            .get(&site.body_name)
            .into_iter()
            .flat_map(|set| set.iter())
            .filter(|f| **f == site.body_name || !reg_bodies.contains(f))
            .collect();
        let templates = own_fns
            .iter()
            .map(|f| templates_by_fn.get(*f).copied().unwrap_or(0))
            .sum();
        let memo_scopes = pass_stats
            .memo_scopes_by_fn
            .get(&site.body_name)
            .copied()
            .unwrap_or(0);
        let keyed_lists = pass_stats
            .keyed_lists_by_fn
            .get(&site.body_name)
            .copied()
            .unwrap_or(0);
        let callbacks_stabilized = pass_stats
            .callbacks_by_fn
            .get(&site.body_name)
            .copied()
            .unwrap_or(0);
        components.push(ReactComponentReport {
            name: component_display_name(table, &site.caller),
            role: ReactComponentRole::ExportedRoot,
            renderer,
            reason,
            memo_scopes,
            keyed_lists,
            templates,
            callbacks_stabilized,
            direct_hooks: final_direct_island_fns.contains(&site.body_name),
        });
    }

    let mut seen_children: BTreeSet<JsName> = BTreeSet::new();
    for (idx, site) in reg_sites.iter().enumerate() {
        if !active_live.contains(&site.comp_body) || !seen_children.insert(site.comp_body.clone()) {
            continue;
        }
        let is_dom = dom_child_indices.contains(&idx);
        let (renderer, reason) = if is_dom {
            (ReactRenderer::DirectDom, None)
        } else {
            (
                ReactRenderer::ReactVdom,
                Some(dom_child_fallback_reason(
                    site,
                    root_modes,
                    reachable_by_root,
                    island_facts,
                )),
            )
        };
        components.push(ReactComponentReport {
            name: site
                .display_name
                .clone()
                .unwrap_or_else(|| component_display_name(table, &site.comp_body)),
            role: ReactComponentRole::InternalChild,
            renderer,
            reason,
            memo_scopes: pass_stats
                .memo_scopes_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            keyed_lists: pass_stats
                .keyed_lists_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            templates: templates_by_fn.get(&site.comp_body).copied().unwrap_or(0),
            callbacks_stabilized: pass_stats
                .callbacks_by_fn
                .get(&site.comp_body)
                .copied()
                .unwrap_or(0),
            direct_hooks: final_direct_island_fns.contains(&site.comp_body),
        });
    }

    components.sort_by(|a, b| a.role.cmp(&b.role).then_with(|| a.name.cmp(&b.name)));

    let total_callbacks: u32 = pass_stats.callbacks_by_fn.values().copied().sum();
    ReactArtifactReport {
        schema: REACT_REPORT_SCHEMA,
        browser_dom_only: runtime.browser_dom_only,
        templates_synthesized,
        custom_hooks_memoized: pass_stats.custom_hooks_memoized,
        callbacks_stabilized: total_callbacks,
        zero_copy_slots: pass_stats.zero_copy_slots,
        scalar_states_unboxed: pass_stats.scalar_states_unboxed,
        plugins: ReactPluginUsage {
            ctx: final_plugins.ctx,
            portal: final_plugins.portal,
            extra_hooks: final_plugins.extra_hooks,
            child: final_plugins.child,
            svg: final_plugins.svg,
            style: final_plugins.style,
            bool_attr: final_plugins.bool_attr,
            templates: final_plugins.tpl,
        },
        components,
    }
}

fn compute_reachability_per_root(
    roots: &BTreeSet<JsName>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    runtime_fns: &BTreeSet<JsName>,
) -> BTreeMap<JsName, BTreeSet<JsName>> {
    let mut out = BTreeMap::new();
    for root in roots {
        let mut seen = BTreeSet::from([root.clone()]);
        let mut work = vec![root.clone()];
        while let Some(cur) = work.pop() {
            let Some(scan) = local_scans.get(&cur) else {
                continue;
            };
            for callee in scan_render_callees(scan, reg_sites) {
                if !runtime_fns.contains(&callee) && seen.insert(callee.clone()) {
                    work.push(callee);
                }
            }
        }
        out.insert(root.clone(), seen);
    }
    out
}

fn classify_dom_children(
    reg_sites: &[RegisteredComponentSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    reachable_by_root: &BTreeMap<JsName, BTreeSet<JsName>>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
) -> BTreeSet<usize> {
    let mut dom_children = BTreeSet::new();
    for (idx, site) in reg_sites.iter().enumerate() {
        if site.force_react {
            continue;
        }
        let Some(cf) = island_facts.get(&site.comp_body) else {
            continue;
        };
        if cf.has_unsupported_hook || cf.calls_error_or_suspense || cf.has_foreign_comp {
            continue;
        }
        let mut reached_by_island = false;
        let mut all_reaching_provide_ctx = true;
        for (root_body, reach) in reachable_by_root {
            if !reach.contains(&site.comp_body) {
                continue;
            }
            if matches!(
                root_modes.get(root_body),
                Some(IslandMode::PureDom | IslandMode::HybridDom)
            ) {
                reached_by_island = true;
            }
            if !island_facts
                .get(root_body)
                .is_some_and(|rf| rf.provides_context)
            {
                all_reaching_provide_ctx = false;
            }
        }
        if !reached_by_island {
            continue;
        }
        if cf.reads_context && !cf.provides_context && !all_reaching_provide_ctx {
            continue;
        }
        dom_children.insert(idx);
    }
    dom_children
}

fn collect_hook_rewrite_targets(
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
    runtime_fns: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let mut seen = BTreeSet::new();
    let mut work = Vec::new();
    for site in root_sites {
        if matches!(
            root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            for seed in [&site.body_name, &site.cb_fn_name] {
                if !runtime_fns.contains(seed) && seen.insert(seed.clone()) {
                    work.push(seed.clone());
                }
            }
        }
    }

    while let Some(cur) = work.pop() {
        let Some(scan) = local_scans.get(&cur) else {
            continue;
        };
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !runtime_fns.contains(c) && seen.insert(c.clone()) {
                work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if dom_child_indices.contains(&site_idx) {
                let comp_body = &reg_sites[site_idx].comp_body;
                if !runtime_fns.contains(comp_body) && seen.insert(comp_body.clone()) {
                    work.push(comp_body.clone());
                }
            }
        }
    }
    seen
}

#[derive(Clone, Copy)]
enum ValConsumer {
    OpArg {
        block: RBlockId,
        op_idx: usize,
        arg_idx: usize,
    },
    UniqueReturn,
    SyncHookInitArg0,
}

pub(super) fn compute_post_inline_live(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> BTreeSet<JsName> {
    let mut active = BTreeSet::new();
    let mut work = Vec::new();
    for name in live {
        let is_seed = match table.get(name) {
            None => true,
            Some(item) => {
                item.linkage.is_root()
                    || item.linkage.is_exported()
                    || item.dts.is_some()
                    || item.kind != ItemKind::Fn
                    || !matches!(funcs.get(name), Some(Ok(_)))
                    || matches!(
                        item.jir.body().and_then(Body::semantic),
                        Some(
                            BodySemantic::JsExport
                                | BodySemantic::JsExportUnchecked
                                | BodySemantic::JsExportOut
                                | BodySemantic::PanicImpl
                        )
                    )
            }
        };
        if is_seed && active.insert(name.clone()) {
            work.push(name.clone());
        }
    }

    if active.is_empty() {
        return live.clone();
    }

    while let Some(cur) = work.pop() {
        let mut push_ref = |target: &str| {
            let js_name = JsName::new(target.to_owned());
            if live.contains(&js_name) && active.insert(js_name.clone()) {
                work.push(js_name);
            }
        };

        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur),
            table.get(&cur).and_then(|it| it.jir.interns()),
        ) else {
            if let Some(item) = table.get(&cur) {
                for r in &item.refs {
                    push_ref(r.as_str());
                }
            }
            continue;
        };

        for blk in &func.blocks {
            for op in blk.all_ops() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        for_each_const_global_ref(tree, interns, &mut push_ref);
                    }
                    OpKind::Cast { from, to, .. } => {
                        collect_type_fn_refs(*from, interns, items, &mut push_ref);
                        collect_type_fn_refs(*to, interns, items, &mut push_ref);
                    }
                    OpKind::Intrinsic {
                        fallback, types, ..
                    } => {
                        if let Some(fb) = fallback {
                            if let Some(cname) = interns.str(fb.link_name) {
                                push_ref(cname);
                            }
                        }
                        for &ty in types {
                            collect_type_fn_refs(ty, interns, items, &mut push_ref);
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(cname) = interns.str(target.link_name) {
                            push_ref(cname);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(payload) = semantic {
                            // `CallSemantic::Host` is lowered directly at the call site; its Rust
                            // `RCallee::Direct` stub body is never invoked at runtime, whereas its
                            // recorded `helpers` and closure/fn-def arguments are.
                            for (_, helper) in payload.helpers() {
                                if let Some(cname) = interns.str(helper.link_name) {
                                    push_ref(cname);
                                }
                                if let Some(entry) = items.get(&helper.item) {
                                    push_ref(&entry.name);
                                }
                            }
                            for &arg in args {
                                collect_type_fn_refs(
                                    func.values[arg].ty,
                                    interns,
                                    items,
                                    &mut push_ref,
                                );
                            }
                        } else {
                            match callee {
                                RCallee::Direct { link_name, .. } => {
                                    if let Some(cname) = interns.str(*link_name) {
                                        push_ref(cname);
                                    }
                                }
                                RCallee::Indirect { signature, .. } => {
                                    if let Some(targets) =
                                        facts.graph.fn_pointer_targets.get(signature)
                                    {
                                        for item_id in targets {
                                            if let Some(names) = facts.graph.by_item.get(item_id) {
                                                for n in names {
                                                    push_ref(n.as_str());
                                                }
                                            }
                                        }
                                    }
                                }
                                RCallee::Virtual { .. }
                                | RCallee::Foreign { .. }
                                | RCallee::Runtime { .. }
                                | RCallee::Nop => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    active
}

fn collect_type_fn_refs(ty: TypeId, interns: &Interns, items: &ItemIndex, mut f: impl FnMut(&str)) {
    let mut cur = interns.types.peeled(ty);
    for _ in 0..4 {
        let Some(desc) = interns.types.get(cur) else {
            break;
        };
        match &desc.kind {
            TypeKind::Reference { pointee, .. } => {
                cur = interns.types.peeled(*pointee);
            }
            TypeKind::Closure {
                def,
                fn_pointer_shim,
                ..
            } => {
                let item = ItemId {
                    definition: *def,
                    instantiation: cur.0,
                };
                if let Some(entry) = items.get(&item) {
                    f(&entry.name);
                }
                if let Some(shim) = fn_pointer_shim {
                    if let Some(cname) = interns.str(shim.link_name) {
                        f(cname);
                    }
                    if let Some(entry) = items.get(&shim.item) {
                        f(&entry.name);
                    }
                }
                break;
            }
            TypeKind::FnDef { def, instance, .. } => {
                let item = instance.map(|d| d.item).unwrap_or(ItemId {
                    definition: *def,
                    instantiation: cur.0,
                });
                if let Some(entry) = items.get(&item) {
                    f(&entry.name);
                }
                if let Some(inst) = instance {
                    if let Some(cname) = interns.str(inst.link_name) {
                        f(cname);
                    }
                }
                break;
            }
            _ => break,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "whole-program fail-closed greatest-fixpoint identifying hook callers provably inside active islands"
)]
fn compute_direct_hook_fns(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    runtime: &IslandRuntime,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    reg_sites: &[RegisteredComponentSite],
    hook_targets: &BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    if hook_targets.is_empty() {
        return BTreeSet::new();
    }

    let active_root_sites: Vec<RootCallSite> = root_sites
        .iter()
        .filter(|s| active_live.contains(&s.caller))
        .cloned()
        .collect();

    let mut non_func_refs: BTreeSet<JsName> = BTreeSet::new();
    for name in active_live {
        if !matches!(funcs.get(name), Some(Ok(_))) {
            if let Some(item) = table.get(name) {
                for r in &item.refs {
                    non_func_refs.insert(r.clone());
                }
            }
        }
    }

    let mut fn_ptr_targets: BTreeSet<JsName> = BTreeSet::new();
    for targets in facts.graph.fn_pointer_targets.values() {
        for item_id in targets {
            if let Some(names) = facts.graph.by_item.get(item_id) {
                for n in names {
                    fn_ptr_targets.insert(n.clone());
                }
            }
        }
    }

    let trusted_cb_ops = collect_trusted_dispatch_callbacks(
        table,
        funcs,
        active_live,
        items,
        &active_root_sites,
        root_modes,
        &non_func_refs,
        &fn_ptr_targets,
    );

    let mut trusted_entry_fns: BTreeSet<JsName> = BTreeSet::new();
    for site in &active_root_sites {
        if matches!(
            root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            trusted_entry_fns.insert(site.cb_fn_name.clone());
        }
    }
    // Seed with all eligible active post-inline functions (including intermediate wrappers such as
    // `cb_fn_name` that call into `hook_targets` without calling hooks directly), then intersect
    // with `hook_targets` after the greatest fixpoint converges.
    let mut direct: BTreeSet<JsName> = active_live
        .iter()
        .filter(|f| {
            !runtime.runtime_fns.contains(*f)
                && matches!(funcs.get(*f), Some(Ok(_)))
                && table
                    .get(*f)
                    .is_some_and(|it| it.linkage.is_internal() && it.dts.is_none())
                && !fn_ptr_targets.contains(*f)
                && !non_func_refs.contains(*f)
        })
        .cloned()
        .collect();
    for site in reg_sites {
        direct.remove(&site.comp_body);
    }
    for site in &active_root_sites {
        if root_modes.get(&site.body_name) == Some(&IslandMode::VdomOnly) {
            direct.remove(&site.body_name);
            direct.remove(&site.cb_fn_name);
        }
    }

    if direct.is_empty() {
        return direct;
    }

    let mut sync_callers: BTreeMap<JsName, BTreeSet<JsName>> = BTreeMap::new();
    for caller in active_live {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(caller),
            table.get(caller).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let mut du_opt: Option<DefsAndUses> = None;
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                match &op.kind {
                    OpKind::Const(tree) => {
                        for_each_const_fn_ref(tree, interns, |target| {
                            direct.remove(target);
                        });
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct(target),
                        ..
                    } => {
                        if let Some(cname) = interns.str(target.link_name) {
                            direct.remove(cname);
                        }
                    }
                    OpKind::Call {
                        callee,
                        args,
                        semantic,
                        ..
                    } => {
                        if let CallSemantic::Host(payload) = semantic {
                            for (_, helper) in payload.helpers() {
                                if let Some(cname) = interns.str(helper.link_name) {
                                    direct.remove(cname);
                                }
                                if let Some(entry) = items.get(&helper.item) {
                                    direct.remove(entry.name.as_str());
                                }
                            }
                            if let Some(intr) = call_host_intrinsic(op, interns) {
                                let is_trusted_cb =
                                    trusted_cb_ops.contains(&(caller.clone(), bi, oi));
                                for &arg in args {
                                    let Some(cfn) = resolve_closure_fn_name(
                                        func.values[arg].ty,
                                        interns,
                                        items,
                                    ) else {
                                        continue;
                                    };
                                    if !direct.contains(&cfn) {
                                        continue;
                                    }
                                    if is_trusted_cb {
                                        continue;
                                    }
                                    if matches!(
                                        intr,
                                        HostIntrinsic::BoxRef
                                            | HostIntrinsic::BoxMut
                                            | HostIntrinsic::Try
                                    ) {
                                        sync_callers.entry(cfn).or_default().insert(caller.clone());
                                    } else if intr == HostIntrinsic::Callback0 {
                                        let du =
                                            du_opt.get_or_insert_with(|| build_defs_and_uses(func));
                                        if op.result.is_some_and(|rv| {
                                            val_only_flows_to_consumer(
                                                func,
                                                interns,
                                                du,
                                                rv,
                                                ValConsumer::SyncHookInitArg0,
                                            )
                                        }) {
                                            sync_callers
                                                .entry(cfn)
                                                .or_default()
                                                .insert(caller.clone());
                                        } else {
                                            direct.remove(&cfn);
                                        }
                                    } else {
                                        direct.remove(&cfn);
                                    }
                                }
                            } else {
                                for &arg in args {
                                    if let Some(cfn) =
                                        resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                    {
                                        direct.remove(&cfn);
                                    }
                                }
                            }
                        } else if let RCallee::Direct { link_name, .. } = callee {
                            if let Some(cname) = interns.str(*link_name) {
                                if direct.contains(cname) {
                                    sync_callers
                                        .entry(JsName::new(cname.to_owned()))
                                        .or_default()
                                        .insert(caller.clone());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    loop {
        let mut removed = Vec::new();
        for f in &direct {
            match sync_callers.get(f) {
                Some(callers) if !callers.is_empty() => {
                    if callers.iter().any(|c| !direct.contains(c)) {
                        removed.push(f.clone());
                    }
                }
                _ => {
                    if !trusted_entry_fns.contains(f) {
                        removed.push(f.clone());
                    }
                }
            }
        }
        if removed.is_empty() {
            break;
        }
        for f in removed {
            direct.remove(&f);
        }
    }

    direct.retain(|f| hook_targets.contains(f));
    direct
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies PureDom/HybridDom dispatch Callback1 chains do not escape outside island runners"
)]
fn collect_trusted_dispatch_callbacks(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    items: &ItemIndex,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    non_func_refs: &BTreeSet<JsName>,
    fn_ptr_targets: &BTreeSet<JsName>,
) -> BTreeSet<(JsName, RBlockId, usize)> {
    struct CandidateChain {
        cb_op: (JsName, RBlockId, usize),
        helpers: Vec<(JsName, (JsName, RBlockId, usize))>,
    }

    let mut candidates = Vec::new();
    let mut watched_helpers: BTreeSet<JsName> = BTreeSet::new();

    for site in root_sites {
        if !matches!(
            root_modes.get(&site.body_name),
            Some(IslandMode::PureDom | IslandMode::HybridDom)
        ) {
            continue;
        }
        if let Some((cb_op, helpers)) = trace_trusted_dispatch_chain(site, table, funcs, items) {
            for (h, _) in &helpers {
                watched_helpers.insert(h.clone());
            }
            candidates.push(CandidateChain { cb_op, helpers });
        }
    }

    if candidates.is_empty() {
        return BTreeSet::new();
    }

    let mut helper_refs: BTreeMap<JsName, Vec<(JsName, RBlockId, usize)>> = BTreeMap::new();
    let mut helper_disqualified: BTreeSet<JsName> = BTreeSet::new();
    if !watched_helpers.is_empty() {
        for h in &watched_helpers {
            if table
                .get(h)
                .is_none_or(|it| !it.linkage.is_internal() || it.dts.is_some())
                || non_func_refs.contains(h)
                || fn_ptr_targets.contains(h)
            {
                helper_disqualified.insert(h.clone());
            }
        }
        for caller in active_live {
            let (Some(Ok(func)), Some(interns)) = (
                funcs.get(caller),
                table.get(caller).and_then(|it| it.jir.interns()),
            ) else {
                continue;
            };
            for (bi, blk) in func.blocks.iter_enumerated() {
                for (oi, op) in blk.all_ops().enumerate() {
                    match &op.kind {
                        OpKind::Const(tree) => {
                            for_each_const_fn_ref(tree, interns, |target| {
                                if watched_helpers.contains(target) {
                                    helper_disqualified.insert(JsName::new(target.to_owned()));
                                }
                            });
                        }
                        OpKind::Drop {
                            glue: DropGlue::Direct(target),
                            ..
                        } => {
                            if let Some(cname) = interns.str(target.link_name) {
                                if watched_helpers.contains(cname) {
                                    helper_disqualified.insert(JsName::new(cname.to_owned()));
                                }
                            }
                        }
                        OpKind::Call {
                            callee,
                            args,
                            semantic,
                            ..
                        } => {
                            if matches!(semantic, CallSemantic::Host(_)) {
                                for &arg in args {
                                    if let Some(cfn) =
                                        resolve_closure_fn_name(func.values[arg].ty, interns, items)
                                    {
                                        if watched_helpers.contains(&cfn) {
                                            helper_refs.entry(cfn).or_default().push((
                                                caller.clone(),
                                                bi,
                                                oi,
                                            ));
                                        }
                                    }
                                }
                            } else if let RCallee::Direct { link_name, .. } = callee {
                                if let Some(cname) = interns.str(*link_name) {
                                    if watched_helpers.contains(cname) {
                                        helper_refs
                                            .entry(JsName::new(cname.to_owned()))
                                            .or_default()
                                            .push((caller.clone(), bi, oi));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut expected_helper_sites: BTreeMap<JsName, BTreeSet<(JsName, RBlockId, usize)>> =
        BTreeMap::new();
    for cand in &candidates {
        for (h, expected_site) in &cand.helpers {
            expected_helper_sites
                .entry(h.clone())
                .or_default()
                .insert(expected_site.clone());
        }
    }

    let mut trusted = BTreeSet::new();
    for cand in candidates {
        let helpers_ok = cand.helpers.iter().all(|(h, expected_site)| {
            !helper_disqualified.contains(h)
                && helper_refs.get(h).is_some_and(|sites| {
                    !sites.is_empty()
                        && sites.contains(expected_site)
                        && expected_helper_sites
                            .get(h)
                            .is_some_and(|allowed| sites.iter().all(|s| allowed.contains(s)))
                })
        });
        if helpers_ok {
            trusted.insert(cand.cb_op);
        }
    }
    trusted
}

#[expect(
    clippy::type_complexity,
    reason = "private dispatch-chain tracer returning (callback op site, intermediate helper sites)"
)]
fn trace_trusted_dispatch_chain(
    site: &RootCallSite,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    items: &ItemIndex,
) -> Option<(
    (JsName, RBlockId, usize),
    Vec<(JsName, (JsName, RBlockId, usize))>,
)> {
    let mut cur_fn = site.caller.clone();
    let (Some(Ok(caller_func)), Some(_)) = (
        funcs.get(&cur_fn),
        table.get(&cur_fn).and_then(|it| it.jir.interns()),
    ) else {
        return None;
    };
    let dispatch_op = caller_func.blocks[site.block].op(site.op_idx)?;
    let OpKind::Call { args, .. } = &dispatch_op.kind else {
        return None;
    };
    let mut cur_val = *args.get(1)?;
    let mut cur_consumer = ValConsumer::OpArg {
        block: site.block,
        op_idx: site.op_idx,
        arg_idx: 1,
    };
    let mut helpers = Vec::new();
    let mut visited_fns = BTreeSet::from([cur_fn.clone()]);

    for _ in 0..4 {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(&cur_fn),
            table.get(&cur_fn).and_then(|it| it.jir.interns()),
        ) else {
            return None;
        };
        let du = build_defs_and_uses(func);
        let peeled = peel_value(func, interns, &du.defs, cur_val);
        let (def_bi, def_oi) = du.defs[peeled]?;
        if !val_only_flows_to_consumer(func, interns, &du, peeled, cur_consumer) {
            return None;
        }
        let def_op = func.blocks[def_bi].op(def_oi)?;
        match call_host_intrinsic(def_op, interns) {
            Some(HostIntrinsic::Callback1) => {
                let OpKind::Call { args, .. } = &def_op.kind else {
                    return None;
                };
                let cb_fn =
                    resolve_closure_fn_name(func.values[*args.first()?].ty, interns, items)?;
                if cb_fn != site.cb_fn_name {
                    return None;
                }
                return Some(((cur_fn, def_bi, def_oi), helpers));
            }
            Some(HostIntrinsic::Once | HostIntrinsic::Init) => {
                let OpKind::Call { args, .. } = &def_op.kind else {
                    return None;
                };
                let once_fn =
                    resolve_closure_fn_name(func.values[*args.first()?].ty, interns, items)?;
                if !visited_fns.insert(once_fn.clone()) {
                    return None;
                }
                let (Some(Ok(of)), Some(_)) = (
                    funcs.get(&once_fn),
                    table.get(&once_fn).and_then(|it| it.jir.interns()),
                ) else {
                    return None;
                };
                let ret_v = unique_return_value(of)?;
                helpers.push((once_fn.clone(), (cur_fn, def_bi, def_oi)));
                cur_fn = once_fn;
                cur_val = ret_v;
                cur_consumer = ValConsumer::UniqueReturn;
            }
            _ => {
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
                let helper_fn = JsName::new(interns.str(*link_name)?.to_owned());
                if !visited_fns.insert(helper_fn.clone()) {
                    return None;
                }
                let (Some(Ok(hf)), Some(_)) = (
                    funcs.get(&helper_fn),
                    table.get(&helper_fn).and_then(|it| it.jir.interns()),
                ) else {
                    return None;
                };
                let ret_v = unique_return_value(hf)?;
                helpers.push((helper_fn.clone(), (cur_fn, def_bi, def_oi)));
                cur_fn = helper_fn;
                cur_val = ret_v;
                cur_consumer = ValConsumer::UniqueReturn;
            }
        }
    }
    None
}

fn val_only_flows_to_consumer(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    root: ValueId,
    consumer: ValConsumer,
) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::from([root]);
    let mut saw_consumer = false;

    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            let mut ok = true;
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) if *rv == v => {
                        if matches!(consumer, ValConsumer::UniqueReturn) {
                            saw_consumer = true;
                        } else {
                            ok = false;
                        }
                    }
                    RTerm::Throw(Some(rv)) if *rv == v => {
                        ok = false;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == v => {
                        ok = false;
                    }
                    term => {
                        term.for_each_target(|t| {
                            for (pos, &arg) in t.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                        if seen.insert(p) {
                                            stack.push(p);
                                        }
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !ok {
                return false;
            }
        }

        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match consumer {
                ValConsumer::OpArg {
                    block,
                    op_idx,
                    arg_idx,
                } if bi == block && oi == op_idx => {
                    let OpKind::Call { args, .. } = &op.kind else {
                        return false;
                    };
                    if args.get(arg_idx) != Some(&v)
                        || args
                            .iter()
                            .enumerate()
                            .any(|(i, &a)| i != arg_idx && a == v)
                    {
                        return false;
                    }
                    saw_consumer = true;
                    continue;
                }
                ValConsumer::SyncHookInitArg0
                    if matches!(supported_hook_method(op, interns), Some("us" | "um")) =>
                {
                    let OpKind::Call { args, .. } = &op.kind else {
                        return false;
                    };
                    if args.first() != Some(&v) || args.iter().skip(1).any(|&a| a == v) {
                        return false;
                    }
                    saw_consumer = true;
                    continue;
                }
                _ => {}
            }

            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Cast { .. } => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    let Some((f, _)) = single_non_zst_field(&interns.types, func.values[r].ty)
                    else {
                        return false;
                    };
                    if fields.get(f as usize) != Some(&v)
                        || fields
                            .iter()
                            .enumerate()
                            .any(|(i, &fv)| i != f as usize && fv == v)
                    {
                        return false;
                    }
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(&interns.types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field) =>
                {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call { args, .. }
                    if matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1 =>
                {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                _ => return false,
            }
        }
    }

    saw_consumer
}

fn for_each_const_fn_ref<'a>(
    root: &'a ConstTree,
    interns: &'a Interns,
    mut f: impl FnMut(&'a str),
) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global {
                target: GlobalReference::Function(target),
                ..
            } => {
                if let Some(name) = interns.str(target.link_name) {
                    f(name);
                }
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner.as_ref());
            }
            _ => {}
        }
    }
}

fn for_each_const_global_ref<'a>(
    root: &'a ConstTree,
    interns: &'a Interns,
    mut f: impl FnMut(&'a str),
) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Global { target, .. } => {
                if let Some(name) = target.link_name().and_then(|s| interns.str(s)) {
                    f(name);
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(name) = interns.str(target.link_name) {
                    f(name);
                }
            }
            ConstTree::Dyn { data, vtable, .. } => {
                if let Some(name) = interns.str(*vtable) {
                    f(name);
                }
                stack.push(data.as_ref());
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { fields, .. } => {
                stack.extend(fields.iter());
            }
            ConstTree::Reference(inner) => {
                stack.push(inner.as_ref());
            }
            _ => {}
        }
    }
}

// =================================================================================================
// Phase 4: PreAbi JIR-R Rewriting
// =================================================================================================

enum HookRewriteResult {
    Unchanged,
    Committed,
    RolledBack,
}

enum StagedHookRewrite {
    Unchanged,
    Staged(Box<(VerifiedFunc<PreAbi>, Interns)>),
    RolledBack,
}

fn rewrite_hooks_in_func(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &JsName,
    runtime: &IslandRuntime,
) -> HookRewriteResult {
    match stage_hook_rewrite_in_func(table, funcs, fn_name, runtime, false) {
        StagedHookRewrite::Unchanged => HookRewriteResult::Unchanged,
        StagedHookRewrite::Staged(staged) => {
            let (updated, next_interns) = *staged;
            commit_hook_rewrite(table, funcs, fn_name, runtime, updated, next_interns);
            HookRewriteResult::Committed
        }
        StagedHookRewrite::RolledBack => HookRewriteResult::RolledBack,
    }
}

fn commit_hook_rewrite(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    updated: VerifiedFunc<PreAbi>,
    next_interns: Interns,
) {
    if let Some(item) = table.get_mut(fn_name) {
        item.jir.use_interns(next_interns);
        add_item_ref(item, &runtime.rt_name);
    }
    if let Some(Ok(func_mut)) = funcs.get_mut(fn_name) {
        *func_mut = updated;
    }
}

fn stage_hook_rewrite_in_func(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    direct: bool,
) -> StagedHookRewrite {
    let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
        return StagedHookRewrite::Unchanged;
    };
    let Some(Ok(func)) = funcs.get(fn_name) else {
        return StagedHookRewrite::Unchanged;
    };

    let has_any_hook = func.blocks.iter().any(|blk| {
        blk.all_ops()
            .any(|op| supported_hook_method(op, orig_interns).is_some())
    });
    if !has_any_hook {
        return StagedHookRewrite::Unchanged;
    }

    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_rt_name = next_interns.intern_str(runtime.rt_name.as_str());
    let guard_ids = if direct {
        None
    } else {
        Some((
            next_interns.intern_str(HostIntrinsic::Truthy.section_name()),
            next_interns.intern_str(ACTIVE_CTRL_PROP),
        ))
    };

    // Pre-intern encoded `JsOp::Method` descriptors for every supported hook call in `func`.
    let mut method_bytes: BTreeMap<(RBlockId, usize), BytesId> = BTreeMap::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.plain_ops.iter().enumerate() {
            if let Some(method_name) = supported_hook_method(op, orig_interns) {
                let bytes_id = intern_rt_method_desc(&mut next_interns, op, method_name);
                method_bytes.insert((bi, oi), bytes_id);
            }
        }
        if let Some(inv) = blk.invoke_op() {
            if let Some(method_name) = supported_hook_method(inv.as_op(), orig_interns) {
                let bytes_id = intern_rt_method_desc(&mut next_interns, inv.as_op(), method_name);
                method_bytes.insert((bi, blk.plain_ops.len()), bytes_id);
            }
        }
    }

    let outcome = try_rewrite_func(
        func,
        &next_interns.types,
        |candidate| {
            apply_hook_rewrites(
                candidate,
                &ids,
                runtime.rt_item,
                s_rt_name,
                guard_ids,
                &method_bytes,
            );
            Some(())
        },
        |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
    );

    match outcome {
        TxOutcome::Committed { func: updated, .. } => {
            StagedHookRewrite::Staged(Box::new((updated, next_interns)))
        }
        TxOutcome::Unchanged => StagedHookRewrite::Unchanged,
        TxOutcome::RolledBack(_) => StagedHookRewrite::RolledBack,
    }
}

fn intern_rt_method_desc(interns: &mut Interns, orig_op: &Op, method_name: &str) -> BytesId {
    let mut slots = BTreeMap::new();
    if let Some(orig_desc) = decode_extern_desc(orig_op, interns) {
        for (slot, facts) in orig_desc.slots {
            let shifted = match slot {
                Slot::Parameter(idx) => Slot::Parameter(idx + 1),
                Slot::Result => Slot::Result,
            };
            slots.insert(shifted, facts);
        }
    }
    let encoded = Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: method_name.to_owned(),
        slots,
    }
    .encode();
    let body = encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix");
    interns.intern_bytes(body.as_bytes())
}

fn apply_hook_rewrites(
    candidate: &mut Func,
    ids: &SynthIds,
    rt_item: ItemId,
    s_rt_name: StrId,
    guard_ids: Option<(StrId, StrId)>,
    method_bytes: &BTreeMap<(RBlockId, usize), BytesId>,
) {
    let orig_plain_lens: Vec<usize> = candidate.blocks.iter().map(|b| b.plain_ops.len()).collect();

    // Prepend `rt_val = dom_island_rt()` at index 0 of `RBlockId(0)` so it dominates every
    // reachable block, shifting entry block op indices by +1.
    let entry_origin = candidate.blocks[RBlockId(0)]
        .plain_ops
        .first()
        .map(|op| op.origin)
        .or_else(|| {
            candidate.blocks[RBlockId(0)]
                .invoke_op()
                .map(|op| op.origin)
        })
        .unwrap_or(OriginId(0));
    let rt_val = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, entry_origin);
    candidate.blocks[RBlockId(0)].plain_ops.insert(
        0,
        Op {
            result: Some(rt_val),
            origin: entry_origin,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: rt_item,
                    link_name: s_rt_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        },
    );

    for (bi_idx, &orig_len) in orig_plain_lens.iter().enumerate() {
        let bi = RBlockId(bi_idx as u32);
        let entry_shift = usize::from(bi == RBlockId(0));

        // 1. Rewrite `RTerm::Invoke` hook call first so earlier plain_ops indices stay intact.
        if let Some(&bytes_id) = method_bytes.get(&(bi, orig_len)) {
            if let Some((s_truthy, s_a)) = guard_ids {
                split_invoke_hook_call(candidate, bi, rt_val, bytes_id, ids, s_truthy, s_a);
            } else {
                replace_invoke_hook_call_direct(candidate, bi, rt_val, bytes_id, ids);
            }
        }

        // 2. Rewrite plain hook calls in descending index order so earlier indices never shift.
        for orig_oi in (0..orig_len).rev() {
            let Some(&bytes_id) = method_bytes.get(&(bi, orig_oi)) else {
                continue;
            };
            let cur_oi = orig_oi + entry_shift;
            if let Some((s_truthy, s_a)) = guard_ids {
                split_plain_hook_call(candidate, bi, cur_oi, rt_val, bytes_id, ids, s_truthy, s_a);
            } else {
                let island_op = {
                    let orig_op = &candidate.blocks[bi].plain_ops[cur_oi];
                    build_island_method_op(orig_op, rt_val, bytes_id, orig_op.result, ids)
                };
                candidate.blocks[bi].plain_ops[cur_oi] = island_op;
            }
        }
    }
}

fn replace_invoke_hook_call_direct(
    candidate: &mut Func,
    bi: RBlockId,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    ids: &SynthIds,
) {
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
    let RTerm::Invoke {
        op: orig_invoke,
        normal,
        unwind,
    } = old_term
    else {
        candidate.blocks[bi].term = old_term;
        return;
    };
    let orig_op = orig_invoke.into_op();
    let island_op = build_island_method_op(&orig_op, rt_val, method_bytes_id, orig_op.result, ids);
    candidate.blocks[bi].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(island_op).expect("invariant: call op is throwing")),
        normal,
        unwind,
    };
}

fn split_invoke_hook_call(
    candidate: &mut Func,
    bi: RBlockId,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    ids: &SynthIds,
    s_truthy: StrId,
    s_a: StrId,
) {
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
    let RTerm::Invoke {
        op: orig_invoke,
        normal: orig_normal,
        unwind: orig_unwind,
    } = old_term
    else {
        candidate.blocks[bi].term = old_term;
        return;
    };

    let orig_op = orig_invoke.into_op();
    let origin = orig_op.origin;
    let orig_res = orig_op.result;

    let (res_island, res_vdom) = alloc_branch_results(candidate, orig_res, origin);
    let island_op = build_island_method_op(&orig_op, rt_val, method_bytes_id, res_island, ids);
    let mut vdom_op = orig_op;
    vdom_op.result = res_vdom;

    let island_bb = push_empty_block(candidate);
    let island_norm_bb = push_empty_block(candidate);
    let vdom_bb = push_empty_block(candidate);
    let vdom_norm_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);

    if let Some(r) = orig_res {
        candidate.blocks[cont_bb].params.push(r);
    }
    candidate.blocks[cont_bb].term = RTerm::Goto(orig_normal);

    candidate.blocks[island_bb].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(island_op).expect("invariant: call op is throwing")),
        normal: BlockTarget {
            block: island_norm_bb,
            args: Vec::new(),
        },
        unwind: orig_unwind.clone(),
    };
    candidate.blocks[island_norm_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_island.into_iter().collect(),
    });

    candidate.blocks[vdom_bb].term = RTerm::Invoke {
        op: Box::new(InvokeOp::try_from_op(vdom_op).expect("invariant: call op is throwing")),
        normal: BlockTarget {
            block: vdom_norm_bb,
            args: Vec::new(),
        },
        unwind: orig_unwind,
    };
    candidate.blocks[vdom_norm_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_vdom.into_iter().collect(),
    });

    emit_active_island_branch(
        candidate, bi, rt_val, island_bb, vdom_bb, ids, s_truthy, s_a, origin,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "splits one plain hook op into an rt.a-guarded diamond reusing orig_res as cont_bb param"
)]
fn split_plain_hook_call(
    candidate: &mut Func,
    bi: RBlockId,
    oi: usize,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    ids: &SynthIds,
    s_truthy: StrId,
    s_a: StrId,
) {
    let tail_ops = candidate.blocks[bi].plain_ops.split_off(oi + 1);
    let orig_op = candidate.blocks[bi]
        .plain_ops
        .pop()
        .expect("invariant: split index exists");
    let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);

    let origin = orig_op.origin;
    let orig_res = orig_op.result;

    let (res_island, res_vdom) = alloc_branch_results(candidate, orig_res, origin);
    let island_op = build_island_method_op(&orig_op, rt_val, method_bytes_id, res_island, ids);
    let mut vdom_op = orig_op;
    vdom_op.result = res_vdom;

    let island_bb = push_empty_block(candidate);
    let vdom_bb = push_empty_block(candidate);
    let cont_bb = push_empty_block(candidate);

    if let Some(r) = orig_res {
        candidate.blocks[cont_bb].params.push(r);
    }
    candidate.blocks[cont_bb].plain_ops = tail_ops;
    candidate.blocks[cont_bb].term = old_term;

    candidate.blocks[island_bb].plain_ops.push(island_op);
    candidate.blocks[island_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_island.into_iter().collect(),
    });

    candidate.blocks[vdom_bb].plain_ops.push(vdom_op);
    candidate.blocks[vdom_bb].term = RTerm::Goto(BlockTarget {
        block: cont_bb,
        args: res_vdom.into_iter().collect(),
    });

    emit_active_island_branch(
        candidate, bi, rt_val, island_bb, vdom_bb, ids, s_truthy, s_a, origin,
    );
}

fn alloc_branch_results(
    candidate: &mut Func,
    orig_res: Option<ValueId>,
    origin: OriginId,
) -> (Option<ValueId>, Option<ValueId>) {
    let Some(r) = orig_res else {
        return (None, None);
    };
    let ty = candidate.values[r].ty;
    let carrier = candidate.values[r].carrier;
    let r_island = candidate.push_value(ty, carrier, origin);
    let r_vdom = candidate.push_value(ty, carrier, origin);
    (Some(r_island), Some(r_vdom))
}

fn build_island_method_op(
    orig_op: &Op,
    rt_val: ValueId,
    method_bytes_id: BytesId,
    res_island: Option<ValueId>,
    ids: &SynthIds,
) -> Op {
    let OpKind::Call { args, .. } = &orig_op.kind else {
        unreachable!("invariant: supported hook op is OpKind::Call");
    };
    let mut island_args = Vec::with_capacity(args.len() + 1);
    island_args.push(rt_val);
    island_args.extend_from_slice(args);
    Op {
        result: res_island,
        origin: orig_op.origin,
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: synthetic_def(201),
                    instantiation: 0,
                },
                link_name: ids.base.s_memo_synth,
            },
            args: island_args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(method_bytes_id)),
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits PropGet(rt, \"a\") -> Truthy -> Switch(island_bb / vdom_bb)"
)]
fn emit_active_island_branch(
    candidate: &mut Func,
    bi: RBlockId,
    rt_val: ValueId,
    island_bb: RBlockId,
    vdom_bb: RBlockId,
    ids: &SynthIds,
    s_truthy: StrId,
    s_a: StrId,
    origin: OriginId,
) {
    let active = emit_prop_get_str(candidate, bi, ids, rt_val, s_a, origin);
    let is_active = candidate.push_value(ids.base.bool_ty, Carrier::Baseline, origin);
    candidate.blocks[bi].plain_ops.push(host_marker_op(
        Some(is_active),
        origin,
        s_truthy,
        ids.base.s_memo_synth,
        vec![active],
        202,
    ));
    emit_branch_bool(candidate, bi, ids, is_active, island_bb, vdom_bb);
}

fn tag_dom_children(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
) -> BTreeSet<JsName> {
    let mut by_caller: BTreeMap<JsName, Vec<&RegisteredComponentSite>> = BTreeMap::new();
    for &idx in dom_child_indices {
        let site = &reg_sites[idx];
        if site.result_val.is_some() {
            by_caller
                .entry(site.reg_caller.clone())
                .or_default()
                .push(site);
        }
    }

    let mut touched = BTreeSet::new();
    for (caller, mut sites) in by_caller {
        let Some(orig_interns) = table.get(&caller).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();
        let ids = ensure_synth_interns(&mut next_interns);
        let s_propset = next_interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_dom_prop = next_interns.intern_str(DOM_CHILD_PROP);

        // Sort descending by `(block, op_idx)` so inserting ops after plain sites never shifts
        // earlier sites in the same block.
        sites.sort_by(|a, b| b.block.cmp(&a.block).then_with(|| b.op_idx.cmp(&a.op_idx)));

        let Some(Ok(func_mut)) = funcs.get_mut(&caller) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &next_interns.types,
            |candidate| {
                let mut changed = false;
                for site in &sites {
                    let Some(reg_val) = site.result_val else {
                        continue;
                    };
                    if site.is_invoke {
                        let RTerm::Invoke {
                            op: inv, normal, ..
                        } = &candidate.blocks[site.block].term
                        else {
                            continue;
                        };
                        let origin = inv.origin;
                        let norm_bb = normal.block;
                        let ops = build_dom_tag_ops(
                            candidate, reg_val, &ids, s_propset, s_dom_prop, origin,
                        );
                        candidate.blocks[norm_bb].plain_ops.splice(0..0, ops);
                        changed = true;
                    } else {
                        let Some(op) = candidate.blocks[site.block].plain_ops.get(site.op_idx)
                        else {
                            continue;
                        };
                        let origin = op.origin;
                        let ops = build_dom_tag_ops(
                            candidate, reg_val, &ids, s_propset, s_dom_prop, origin,
                        );
                        let insert_at = site.op_idx + 1;
                        candidate.blocks[site.block]
                            .plain_ops
                            .splice(insert_at..insert_at, ops);
                        changed = true;
                    }
                }
                changed.then_some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );

        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&caller) {
                item.jir.use_interns(next_interns);
            }
            *func_mut = updated;
            touched.insert(caller);
        }
    }
    touched
}

fn build_dom_tag_ops(
    candidate: &mut Func,
    reg_val: ValueId,
    ids: &SynthIds,
    s_propset: StrId,
    s_dom_prop: StrId,
    origin: OriginId,
) -> [Op; 3] {
    let k = candidate.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
    let k_op = Op {
        result: Some(k),
        origin,
        kind: OpKind::Const(ConstTree::Str(s_dom_prop)),
    };
    let one = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
    let one_op = Op {
        result: Some(one),
        origin,
        kind: OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
    };
    let set_op = host_marker_op(
        None,
        origin,
        s_propset,
        ids.base.s_memo_synth,
        vec![reg_val, k, one],
        203,
    );
    [k_op, one_op, set_op]
}

fn rewrite_dispatch_sites(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    runtime: &IslandRuntime,
) -> BTreeSet<JsName> {
    let mut by_caller: BTreeMap<JsName, Vec<&RootCallSite>> = BTreeMap::new();
    for site in root_sites {
        by_caller.entry(site.caller.clone()).or_default().push(site);
    }

    let mut touched = BTreeSet::new();
    for (caller, sites) in by_caller {
        let Some(orig_interns) = table.get(&caller).and_then(|it| it.jir.interns()) else {
            continue;
        };
        let mut next_interns = orig_interns.clone();

        // Pre-resolve target (ItemId, StrId, JsName, arg_mode) for every site in `caller`.
        enum DispatchRewrite {
            IslandRunner { item: ItemId, link_name: StrId },
            DirectProps { item: ItemId, link_name: StrId },
            DirectEmpty { item: ItemId, link_name: StrId },
        }
        let mut planned: Vec<(&RootCallSite, DispatchRewrite)> = Vec::new();
        let mut added_refs: Vec<JsName> = Vec::new();

        for site in sites {
            let mode = root_modes
                .get(&site.body_name)
                .copied()
                .unwrap_or(IslandMode::VdomOnly);
            match mode {
                IslandMode::PureDom => {
                    let link_name = next_interns.intern_str(runtime.run_pure_name.as_str());
                    added_refs.push(runtime.run_pure_name.clone());
                    planned.push((
                        site,
                        DispatchRewrite::IslandRunner {
                            item: runtime.run_pure_item,
                            link_name,
                        },
                    ));
                }
                IslandMode::HybridDom => {
                    let link_name = next_interns.intern_str(runtime.run_hybrid_name.as_str());
                    added_refs.push(runtime.run_hybrid_name.clone());
                    planned.push((
                        site,
                        DispatchRewrite::IslandRunner {
                            item: runtime.run_hybrid_item,
                            link_name,
                        },
                    ));
                }
                IslandMode::VdomOnly => match &site.direct_call {
                    DirectBodyCall::OneArgRawProps(item, name) => {
                        let link_name = next_interns.intern_str(name.as_str());
                        added_refs.push(name.clone());
                        planned.push((
                            site,
                            DispatchRewrite::DirectProps {
                                item: *item,
                                link_name,
                            },
                        ));
                    }
                    DirectBodyCall::ZeroArg(item, name) => {
                        let link_name = next_interns.intern_str(name.as_str());
                        added_refs.push(name.clone());
                        planned.push((
                            site,
                            DispatchRewrite::DirectEmpty {
                                item: *item,
                                link_name,
                            },
                        ));
                    }
                    DirectBodyCall::Fallback => {}
                },
            }
        }

        if planned.is_empty() {
            continue;
        }

        let Some(Ok(func_mut)) = funcs.get_mut(&caller) else {
            continue;
        };
        let outcome = try_rewrite_func(
            func_mut,
            &next_interns.types,
            |candidate| {
                let mut changed = false;
                for (site, rw) in &planned {
                    let apply_to_call = |op: &mut Op| -> bool {
                        let OpKind::Call { callee, args, .. } = &mut op.kind else {
                            return false;
                        };
                        if args.len() != 3 {
                            return false;
                        }
                        let raw_props = args[0];
                        let body_fn = args[1];
                        match *rw {
                            DispatchRewrite::IslandRunner { item, link_name } => {
                                *callee = RCallee::Direct { item, link_name };
                                *args = vec![raw_props, body_fn];
                            }
                            DispatchRewrite::DirectProps { item, link_name } => {
                                *callee = RCallee::Direct { item, link_name };
                                *args = vec![raw_props];
                            }
                            DispatchRewrite::DirectEmpty { item, link_name } => {
                                *callee = RCallee::Direct { item, link_name };
                                args.clear();
                            }
                        }
                        true
                    };

                    if site.is_invoke {
                        let old_term = std::mem::replace(
                            &mut candidate.blocks[site.block].term,
                            RTerm::Unreachable,
                        );
                        if let RTerm::Invoke {
                            op: inv,
                            normal,
                            unwind,
                        } = old_term
                        {
                            let mut op = inv.into_op();
                            if apply_to_call(&mut op) {
                                changed = true;
                            }
                            candidate.blocks[site.block].term = RTerm::Invoke {
                                op: Box::new(
                                    InvokeOp::try_from_op(op)
                                        .expect("invariant: rewritten dispatch call is throwing"),
                                ),
                                normal,
                                unwind,
                            };
                        } else {
                            candidate.blocks[site.block].term = old_term;
                        }
                    } else if let Some(op) =
                        candidate.blocks[site.block].plain_ops.get_mut(site.op_idx)
                    {
                        if apply_to_call(op) {
                            changed = true;
                        }
                    }
                }
                changed.then_some(())
            },
            |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
        );

        if let TxOutcome::Committed { func: updated, .. } = outcome {
            if let Some(item) = table.get_mut(&caller) {
                item.jir.use_interns(next_interns);
                for target in &added_refs {
                    add_item_ref(item, target);
                }
            }
            *func_mut = updated;
            touched.insert(caller);
        }
    }
    touched
}

fn add_item_ref(item: &mut LinkItem, target: &JsName) {
    item.refs.insert(target.clone());
    if let Some(summary) = item.jir.summary_mut() {
        if !summary.deps.contains(target) {
            summary.deps.push(target.clone());
        }
    }
}

// =================================================================================================
// Phase 3B: Linker-Synthesized Static DOM Templates
// =================================================================================================

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum TplSlotOp {
    Text = 0,
    Class = 1,
    Attr = 2,
    EnumAttr = 3,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum TplStaticVal {
    Str(String),
    U32(u32),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum TplChild {
    TextSlot(u32),
    StaticText(String),
    Element(TplNode),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct TplNode {
    tag: String,
    static_props: Vec<(String, TplStaticVal)>,
    slot_bindings: Vec<(u32, String)>,
    children: Vec<TplChild>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct CanonicalTemplateSpec {
    root_tag: String,
    html_str: String,
    slot_ops: Vec<TplSlotOp>,
    slot_attrs: Option<Vec<Option<String>>>,
    root_tree: TplNode,
}

struct HostElemOpInfo {
    tag: String,
    props: Option<ValueId>,
    key: Option<ValueId>,
}

struct MatchedTemplate {
    root_block: RBlockId,
    root_op_idx: usize,
    root_is_invoke: bool,
    key_val: Option<ValueId>,
    spec: CanonicalTemplateSpec,
    slot_vals: Vec<ValueId>,
    host_nodes: usize,
    absorbed_ops: BTreeSet<(RBlockId, usize)>,
    absorbed_elem_ops: BTreeSet<(RBlockId, usize)>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "synthesizes deduplicated static DOM templates across eligible PureDom island functions"
)]
fn synthesize_static_templates(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    runtime: &IslandRuntime,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
    direct_island_fns: &BTreeSet<JsName>,
) -> (
    BTreeSet<JsName>,
    Vec<CanonicalTemplateSpec>,
    BTreeMap<JsName, u32>,
) {
    let targets = collect_template_targets(
        active_live,
        runtime,
        root_sites,
        root_modes,
        island_facts,
        local_scans,
        element_ctors,
        reg_sites,
        dom_child_indices,
    );
    if targets.is_empty() {
        return (BTreeSet::new(), Vec::new(), BTreeMap::new());
    }

    let mut per_func_matches: Vec<(JsName, Vec<MatchedTemplate>)> = Vec::new();
    for fn_name in &targets {
        let (Some(Ok(func)), Some(interns)) = (
            funcs.get(fn_name),
            table.get(fn_name).and_then(|it| it.jir.interns()),
        ) else {
            continue;
        };
        let matched = find_maximal_templates_in_func(func, interns, table, funcs, element_ctors);
        if !matched.is_empty() {
            per_func_matches.push((fn_name.clone(), matched));
        }
    }

    if per_func_matches.is_empty() {
        return (BTreeSet::new(), Vec::new(), BTreeMap::new());
    }

    let mut spec_to_id: BTreeMap<CanonicalTemplateSpec, u32> = BTreeMap::new();
    let mut specs: Vec<CanonicalTemplateSpec> = Vec::new();
    let mut assigned_per_func: Vec<(JsName, Vec<(MatchedTemplate, u32)>)> =
        Vec::with_capacity(per_func_matches.len());

    for (fn_name, matched) in per_func_matches {
        let mut with_ids = Vec::with_capacity(matched.len());
        for m in matched {
            let id = if let Some(&existing) = spec_to_id.get(&m.spec) {
                existing
            } else {
                let next_id = u32::try_from(specs.len()).expect("template count fits in u32");
                spec_to_id.insert(m.spec.clone(), next_id);
                specs.push(m.spec.clone());
                next_id
            };
            with_ids.push((m, id));
        }
        assigned_per_func.push((fn_name, with_ids));
    }

    let mut touched = BTreeSet::new();
    let mut templates_by_fn = BTreeMap::new();
    for (fn_name, matches_with_ids) in assigned_per_func {
        let count = matches_with_ids.len() as u32;
        let use_direct = runtime.browser_dom_only && direct_island_fns.contains(&fn_name);
        if rewrite_templates_in_func(
            table,
            funcs,
            &fn_name,
            runtime,
            use_direct,
            matches_with_ids,
        ) {
            templates_by_fn.insert(fn_name.clone(), count);
            touched.insert(fn_name);
        }
    }

    if touched.is_empty() {
        (touched, Vec::new(), BTreeMap::new())
    } else {
        (touched, specs, templates_by_fn)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "collects PureDom-only template synthesis targets excluding HybridDom, foreign, and runtime functions"
)]
fn collect_template_targets(
    active_live: &BTreeSet<JsName>,
    runtime: &IslandRuntime,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
) -> BTreeSet<JsName> {
    let mut hybrid_reach = BTreeSet::new();
    let mut hybrid_work = Vec::new();
    let mut pure_reach = BTreeSet::new();
    let mut pure_work = Vec::new();

    for site in root_sites {
        if !active_live.contains(&site.caller) {
            continue;
        }
        match root_modes.get(&site.body_name) {
            Some(IslandMode::HybridDom) => {
                for seed in [&site.body_name, &site.cb_fn_name] {
                    if !runtime.runtime_fns.contains(seed) && hybrid_reach.insert(seed.clone()) {
                        hybrid_work.push(seed.clone());
                    }
                }
            }
            Some(IslandMode::PureDom) => {
                for seed in [&site.body_name, &site.cb_fn_name] {
                    if !runtime.runtime_fns.contains(seed) && pure_reach.insert(seed.clone()) {
                        pure_work.push(seed.clone());
                    }
                }
            }
            _ => {}
        }
    }

    while let Some(cur) = hybrid_work.pop() {
        let Some(scan) = local_scans.get(&cur) else {
            continue;
        };
        for c in scan_render_callees(scan, reg_sites) {
            if !runtime.runtime_fns.contains(&c) && hybrid_reach.insert(c.clone()) {
                hybrid_work.push(c);
            }
        }
    }

    while let Some(cur) = pure_work.pop() {
        let Some(scan) = local_scans.get(&cur) else {
            continue;
        };
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !runtime.runtime_fns.contains(c) && pure_reach.insert(c.clone()) {
                pure_work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if dom_child_indices.contains(&site_idx) {
                let comp_body = &reg_sites[site_idx].comp_body;
                if !runtime.runtime_fns.contains(comp_body) && pure_reach.insert(comp_body.clone())
                {
                    pure_work.push(comp_body.clone());
                }
            }
        }
    }

    pure_reach.retain(|f| {
        active_live.contains(f)
            && !runtime.runtime_fns.contains(f)
            && !element_ctors.contains_key(f)
            && !hybrid_reach.contains(f)
            && !island_facts.get(f).is_some_and(|ff| ff.has_foreign_comp)
    });
    pure_reach
}

fn is_void_html_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

fn is_template_safe_html_tag(tag: &str) -> bool {
    if tag.is_empty()
        || !tag.as_bytes()[0].is_ascii_lowercase()
        || !tag
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return false;
    }
    if is_svg_tag(tag) || tag == "math" {
        return false;
    }
    !matches!(
        tag,
        "html"
            | "head"
            | "body"
            | "frameset"
            | "frame"
            | "script"
            | "style"
            | "textarea"
            | "title"
            | "xmp"
            | "iframe"
            | "noembed"
            | "noframes"
            | "plaintext"
            | "noscript"
            | "input"
            | "select"
            | "option"
            | "optgroup"
            | "template"
    )
}

fn is_html_template_nesting_safe(parent: &str, child: &str, ancestors: &[String]) -> bool {
    if is_void_html_tag(parent) || parent == "p" {
        return false;
    }
    match parent {
        "table" => {
            if !matches!(child, "caption" | "colgroup" | "thead" | "tbody" | "tfoot") {
                return false;
            }
        }
        "tbody" | "thead" | "tfoot" => {
            if child != "tr" {
                return false;
            }
        }
        "tr" => {
            if !matches!(child, "td" | "th") {
                return false;
            }
        }
        "colgroup" => {
            if child != "col" {
                return false;
            }
        }
        _ => {
            if matches!(
                child,
                "td" | "th" | "tr" | "caption" | "colgroup" | "thead" | "tbody" | "tfoot" | "col"
            ) {
                return false;
            }
        }
    }
    if matches!(child, "a" | "button" | "form" | "label")
        && ancestors.iter().any(|a| a.as_str() == child)
    {
        return false;
    }
    if parent == "li" && child == "li" {
        return false;
    }
    if matches!(parent, "dt" | "dd") && matches!(child, "dt" | "dd") {
        return false;
    }
    if matches!(parent, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
        && matches!(child, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
    {
        return false;
    }
    true
}

fn parent_allows_text(parent: &str) -> bool {
    !is_void_html_tag(parent)
        && !matches!(
            parent,
            "table" | "tbody" | "thead" | "tfoot" | "tr" | "colgroup"
        )
}

fn is_valid_data_or_aria_attr(key: &str) -> bool {
    let suffix = if let Some(rest) = key.strip_prefix("data-") {
        rest
    } else if let Some(rest) = key.strip_prefix("aria-") {
        rest
    } else {
        return false;
    };
    !suffix.is_empty()
        && suffix
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn classify_template_prop_key(key: &str) -> Option<(TplSlotOp, &str)> {
    match key {
        "className" => Some((TplSlotOp::Class, "class")),
        "htmlFor" => Some((TplSlotOp::Attr, "for")),
        "colSpan" => Some((TplSlotOp::Attr, "colspan")),
        "rowSpan" => Some((TplSlotOp::Attr, "rowspan")),
        "tabIndex" => Some((TplSlotOp::Attr, "tabindex")),
        "id" | "title" | "role" | "name" | "href" | "src" | "alt" | "target" | "rel" | "dir"
        | "lang" | "scope" | "headers" | "placeholder" | "type" => Some((TplSlotOp::Attr, key)),
        k if is_valid_data_or_aria_attr(k) => Some((TplSlotOp::EnumAttr, k)),
        _ => None,
    }
}

fn react_prop_to_html_attr(key: &str) -> &str {
    classify_template_prop_key(key).map_or(key, |(_, attr)| attr)
}

fn escape_html_text_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn escape_html_attr_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
}

fn build_template_html(node: &TplNode, out: &mut String) {
    out.push('<');
    out.push_str(&node.tag);
    for (react_key, val) in &node.static_props {
        let html_attr = react_prop_to_html_attr(react_key);
        out.push(' ');
        out.push_str(html_attr);
        out.push_str("=\"");
        match val {
            TplStaticVal::Str(s) => escape_html_attr_into(s, out),
            TplStaticVal::U32(n) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{n}");
            }
        }
        out.push('"');
    }
    out.push('>');
    if is_void_html_tag(&node.tag) {
        return;
    }
    let mut prev_was_nonempty_static_text = false;
    for (idx, child) in node.children.iter().enumerate() {
        match child {
            TplChild::TextSlot(_) => {
                out.push_str("<!---->");
                prev_was_nonempty_static_text = false;
            }
            TplChild::StaticText(s) => {
                if s.is_empty() {
                    out.push_str("<!---->");
                    prev_was_nonempty_static_text = false;
                } else {
                    if prev_was_nonempty_static_text
                        || (idx == 0
                            && matches!(node.tag.as_str(), "pre" | "listing")
                            && s.starts_with('\n'))
                    {
                        out.push_str("<!--|-->");
                    }
                    escape_html_text_into(s, out);
                    prev_was_nonempty_static_text = true;
                }
            }
            TplChild::Element(sub) => {
                build_template_html(sub, out);
                prev_was_nonempty_static_text = false;
            }
        }
    }
    out.push_str("</");
    out.push_str(&node.tag);
    out.push('>');
}

fn is_provably_text_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(desc) = types.get(ty) else {
        return false;
    };
    if matches!(
        desc.boundary_kind(),
        BoundaryKind::JsString | BoundaryKind::String
    ) || desc.candidate() == RepresentationCandidate::String
    {
        return true;
    }
    if desc.boundary_kind() != BoundaryKind::None || is_host_handle_like(types, ty) {
        return false;
    }
    match &desc.kind {
        TypeKind::Integer { .. } | TypeKind::Float(_) | TypeKind::Char | TypeKind::Str => true,
        TypeKind::Reference { pointee, .. } => types.get(*pointee).is_some_and(|pd| {
            matches!(pd.kind, TypeKind::Str)
                || pd.candidate() == RepresentationCandidate::String
                || matches!(
                    pd.boundary_kind(),
                    BoundaryKind::JsString | BoundaryKind::String
                )
        }),
        _ => false,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed recursive text-leaf proof through Erase, Add, single-field wrappers, and non-entry phis"
)]
fn is_provably_text_leaf(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    val: ValueId,
    visited: &mut BTreeSet<ValueId>,
    depth: u8,
) -> bool {
    if depth >= 10 || !visited.insert(val) {
        return false;
    }
    let ok = (|| {
        if is_provably_text_ty(&interns.types, func.values[val].ty) {
            return true;
        }
        let Some((bi, oi)) = defs[val] else {
            if let Some(incoming) = block_param_incoming_args(func, val) {
                if !incoming.is_empty() {
                    return incoming.iter().all(|&arg| {
                        is_provably_text_leaf(
                            func,
                            interns,
                            defs,
                            table,
                            funcs,
                            arg,
                            visited,
                            depth + 1,
                        )
                    });
                }
            }
            return false;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return false;
        };
        match &op.kind {
            OpKind::Const(ConstTree::Str(_)) => true,
            OpKind::Const(ConstTree::Reference(inner)) => {
                matches!(inner.as_ref(), ConstTree::Str(_))
            }
            OpKind::Copy(s) | OpKind::Move(s) => {
                is_provably_text_leaf(func, interns, defs, table, funcs, *s, visited, depth + 1)
            }
            OpKind::Aggregate { fields, .. } => {
                single_non_zst_field(&interns.types, func.values[val].ty)
                    .and_then(|(f, _)| fields.get(f as usize))
                    .is_some_and(|&inner| {
                        is_provably_text_leaf(
                            func,
                            interns,
                            defs,
                            table,
                            funcs,
                            inner,
                            visited,
                            depth + 1,
                        )
                    })
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                is_provably_text_leaf(func, interns, defs, table, funcs, *base, visited, depth + 1)
            }
            OpKind::Call {
                callee,
                args,
                semantic,
                ..
            } => match call_host_intrinsic(op, interns) {
                Some(HostIntrinsic::Erase | HostIntrinsic::Read) if args.len() == 1 => {
                    is_provably_text_leaf(
                        func,
                        interns,
                        defs,
                        table,
                        funcs,
                        args[0],
                        visited,
                        depth + 1,
                    )
                }
                Some(HostIntrinsic::Add) if args.len() == 2 => {
                    is_provably_text_leaf(
                        func,
                        interns,
                        defs,
                        table,
                        funcs,
                        args[0],
                        visited,
                        depth + 1,
                    ) && is_provably_text_leaf(
                        func,
                        interns,
                        defs,
                        table,
                        funcs,
                        args[1],
                        visited,
                        depth + 1,
                    )
                }
                Some(HostIntrinsic::SlotGet)
                    if args.len() == 2 && is_memo_cache_arr_val(func, interns, defs, args[0]) =>
                {
                    let Some(slot_idx) = const_u32_val(func, &interns.types, defs, args[1]) else {
                        return false;
                    };
                    let cache_base = peel_value(func, interns, defs, args[0]);
                    let mut stored = Vec::new();
                    for blk in &func.blocks {
                        for sop in blk.all_ops() {
                            if call_host_intrinsic(sop, interns) == Some(HostIntrinsic::SlotSet) {
                                if let OpKind::Call { args: sa, .. } = &sop.kind {
                                    if sa.len() == 3
                                        && peel_value(func, interns, defs, sa[0]) == cache_base
                                        && const_u32_val(func, &interns.types, defs, sa[1])
                                            == Some(slot_idx)
                                    {
                                        stored.push(sa[2]);
                                    }
                                }
                            }
                        }
                    }
                    !stored.is_empty()
                        && stored.iter().all(|&sv| {
                            is_provably_text_leaf(
                                func,
                                interns,
                                defs,
                                table,
                                funcs,
                                sv,
                                visited,
                                depth + 1,
                            )
                        })
                }
                _ => {
                    matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 1
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
                        )
                        && is_provably_text_leaf(
                            func,
                            interns,
                            defs,
                            table,
                            funcs,
                            args[0],
                            visited,
                            depth + 1,
                        )
                }
            },
            _ => false,
        }
    })();
    visited.remove(&val);
    ok
}

fn peel_value_with_id_wrap(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..MAX_PEEL_DEPTH {
        let p = peel_value(func, interns, defs, v);
        let Some((bi, oi)) = defs[p] else {
            return p;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            return p;
        };
        if let OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            semantic: CallSemantic::Ordinary,
            ..
        } = &op.kind
        {
            if args.len() == 1
                && interns
                    .str(*link_name)
                    .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
            {
                v = args[0];
                continue;
            }
        }
        return p;
    }
    v
}

fn const_nonneg_u32_peeled(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<u32> {
    let p = peel_value(func, interns, defs, v);
    let (bi, oi) = defs[p]?;
    let op = func.blocks[bi].op(oi)?;
    let OpKind::Const(ConstTree::Scalar { bits, .. }) = &op.kind else {
        return None;
    };
    let TypeKind::Integer { signed, width } = interns
        .types
        .get(interns.types.peeled(func.values[p].ty))?
        .kind
    else {
        return None;
    };
    if !signed {
        u32::try_from(*bits).ok()
    } else {
        let norm = width.normalize(*bits as i128, true);
        u32::try_from(norm).ok()
    }
}

fn match_host_element_op(
    op: &Op,
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
) -> Option<HostElemOpInfo> {
    if let Some(rel) = match_react_element_objlit(op, func, interns, defs) {
        if is_element_clone_objlit(func, interns, defs, rel) {
            return None;
        }
        if react_element_objlit_ref(op, func, interns, defs)
            .is_some_and(|rv| !is_null_or_undef_val(func, interns, defs, rv))
        {
            return None;
        }
        let tag = static_str_peeled(func, interns, defs, rel.tag_or_comp)?;
        if !is_template_safe_html_tag(&tag) {
            return None;
        }
        return Some(HostElemOpInfo {
            tag,
            props: Some(rel.props),
            key: Some(rel.key),
        });
    }
    if let Some(jsx_kind) = match_jsx_call(op, interns) {
        if jsx_kind.is_create_element {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        if args.len() != 2 {
            return None;
        }
        let tag = static_str_peeled(func, interns, defs, args[0])?;
        if !is_template_safe_html_tag(&tag) {
            return None;
        }
        return Some(HostElemOpInfo {
            tag,
            props: Some(args[1]),
            key: None,
        });
    }
    if let OpKind::Call {
        callee: RCallee::Direct { link_name, .. },
        args,
        semantic: CallSemantic::Ordinary,
        ..
    } = &op.kind
    {
        if let Some(ctor) = interns.str(*link_name).and_then(|s| element_ctors.get(s)) {
            if !ctor.template_safe {
                return None;
            }
            let tag = args
                .get(ctor.type_param)
                .and_then(|&at| static_str_peeled(func, interns, defs, at))?;
            if !is_template_safe_html_tag(&tag) {
                return None;
            }
            let props = ctor.props_param.and_then(|pi| args.get(pi).copied());
            let key = ctor.key_param.and_then(|ki| args.get(ki).copied());
            return Some(HostElemOpInfo { tag, props, key });
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies an absorbed ObjLit/ArrLit/Element value has exactly one non-trivial consumer and no mutations"
)]
fn is_sole_consumer_of_val(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    def_val: ValueId,
    consumer_loc: (RBlockId, usize),
    extra_absorbed: &mut Vec<(RBlockId, usize)>,
) -> bool {
    let mut stack = vec![def_val];
    let mut seen = BTreeSet::from([def_val]);
    let mut consumer_hits = 0usize;

    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            return false;
        }
        for &(ubi, uoi) in &du.uses[v] {
            let Some(op) = func.blocks[ubi].op(uoi) else {
                return false;
            };
            if (ubi, uoi) == consumer_loc {
                let mut count = 0usize;
                op.kind.for_each_use(|u| {
                    if u == v {
                        count += 1;
                    }
                });
                consumer_hits += count;
                if consumer_hits > 1 {
                    return false;
                }
                continue;
            }
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Cast { .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    extra_absorbed.push((ubi, uoi));
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    let ok = single_non_zst_field(&interns.types, func.values[r].ty)
                        .and_then(|(f, _)| fields.get(f as usize))
                        .is_some_and(|&fv| fv == v);
                    if !ok {
                        return false;
                    }
                    extra_absorbed.push((ubi, uoi));
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(&interns.types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field) =>
                {
                    let Some(r) = op.result else {
                        return false;
                    };
                    extra_absorbed.push((ubi, uoi));
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    let is_erase_or_read = matches!(
                        call_host_intrinsic(op, interns),
                        Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                    ) && args.len() == 1
                        && args[0] == v;
                    let is_id_wrap = matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 1
                        && args[0] == v
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
                        );
                    if is_erase_or_read || is_id_wrap {
                        let Some(r) = op.result else {
                            return false;
                        };
                        extra_absorbed.push((ubi, uoi));
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    consumer_hits == 1
}

fn is_immutable_slot_carrier(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    val: ValueId,
) -> bool {
    let ty = func.values[val].ty;
    if is_host_handle_like(&interns.types, ty) || is_plain_primitive_scalar(&interns.types, ty) {
        return true;
    }
    if matches!(
        interns.types.get(ty).map(|d| &d.kind),
        Some(TypeKind::Integer { .. } | TypeKind::Float(_) | TypeKind::Char)
    ) {
        return true;
    }
    static_str_peeled(func, interns, defs, val).is_some()
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies SSA dominance and drop/mutation safety when hoisting a slot operand to the template root"
)]
fn slot_val_safe_at_root(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    doms: &Dominators,
    val: ValueId,
    consumer_bi: RBlockId,
    consumer_oi: usize,
    root_bi: RBlockId,
    root_oi: usize,
) -> bool {
    // 1. Verify SSA dominance of `val`'s definition at `(root_bi, root_oi)`.
    if let Some((def_bi, def_oi)) = du.defs[val] {
        if !doms.dominates(def_bi, root_bi) || (def_bi == root_bi && def_oi >= root_oi) {
            return false;
        }
    } else {
        let param_bi = func
            .blocks
            .iter_enumerated()
            .find_map(|(bi, blk)| blk.params.contains(&val).then_some(bi));
        let Some(pbi) = param_bi else {
            return false;
        };
        if !doms.dominates(pbi, root_bi) {
            return false;
        }
    }

    // 2. If `val` is an immutable JS handle/primitive/static str, using it at `root` is always safe.
    if is_immutable_slot_carrier(func, interns, &du.defs, val) {
        return true;
    }

    // 3. Entry parameter without drop glue (e.g., immutable `&str` argument).
    let needs_drop = interns
        .types
        .get(func.values[val].ty)
        .is_none_or(|d| d.layout.needs_drop());
    if !needs_drop && func.blocks[RBlockId(0)].params.contains(&val) {
        return true;
    }

    // 4. Otherwise require same block with no intervening drop/mutation/effectful call.
    if consumer_bi != root_bi || consumer_oi >= root_oi {
        return false;
    }
    let slice_end = root_oi.min(func.blocks[root_bi].plain_ops.len());
    for op in &func.blocks[root_bi].plain_ops[consumer_oi + 1..slice_end] {
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. } => {}
            OpKind::Call { .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(
                        HostIntrinsic::ObjLit
                            | HostIntrinsic::ArrLit
                            | HostIntrinsic::Null
                            | HostIntrinsic::Undefined
                            | HostIntrinsic::Erase
                            | HostIntrinsic::Read
                    )
                ) => {}
            _ => return false,
        }
    }
    true
}

struct SubtreeMatchCtx<'a> {
    func: &'a Func,
    interns: &'a Interns,
    du: &'a DefsAndUses,
    doms: &'a Dominators,
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    element_ctors: &'a BTreeMap<JsName, ElementCtorSummary>,
    root_bi: RBlockId,
    root_oi: usize,
    ancestors: Vec<String>,
    host_nodes: usize,
    static_text_count: usize,
    slots: Vec<(TplSlotOp, Option<String>, ValueId)>,
    absorbed_ops: BTreeSet<(RBlockId, usize)>,
    absorbed_elem_ops: BTreeSet<(RBlockId, usize)>,
}

#[expect(
    clippy::too_many_lines,
    reason = "single fail-closed recursive static HTML host subtree matcher"
)]
fn match_static_subtree(
    ctx: &mut SubtreeMatchCtx<'_>,
    el_bi: RBlockId,
    el_oi: usize,
    is_root: bool,
) -> Option<TplNode> {
    ctx.host_nodes += 1;
    if ctx.host_nodes > MAX_TPL_HOST_NODES {
        return None;
    }
    let op = ctx.func.blocks[el_bi].op(el_oi)?;
    let info = match_host_element_op(op, ctx.func, ctx.interns, &ctx.du.defs, ctx.element_ctors)?;
    if !is_root {
        if info
            .key
            .is_some_and(|k| !is_null_or_undef_val(ctx.func, ctx.interns, &ctx.du.defs, k))
        {
            return None;
        }
        ctx.absorbed_ops.insert((el_bi, el_oi));
        ctx.absorbed_elem_ops.insert((el_bi, el_oi));
    }

    let mut static_props: Vec<(String, TplStaticVal)> = Vec::new();
    let mut slot_bindings: Vec<(u32, String)> = Vec::new();
    let mut children_val: Option<(ValueId, RBlockId, usize)> = None;

    if let Some(props_v) = info.props {
        if !is_null_or_undef_val(ctx.func, ctx.interns, &ctx.du.defs, props_v) {
            let props_def_v = peel_value_with_id_wrap(
                ctx.func,
                ctx.interns,
                &ctx.du.defs,
                ctx.table,
                ctx.funcs,
                props_v,
            );
            let (pbi, poi) = ctx.du.defs[props_def_v]?;
            let props_op = ctx.func.blocks[pbi].op(poi)?;
            if call_host_intrinsic(props_op, ctx.interns) != Some(HostIntrinsic::ObjLit) {
                return None;
            }
            let OpKind::Call { args, .. } = &props_op.kind else {
                return None;
            };
            if !args.len().is_multiple_of(2) {
                return None;
            }
            let mut extra = Vec::new();
            if !is_sole_consumer_of_val(
                ctx.func,
                ctx.interns,
                ctx.du,
                ctx.table,
                ctx.funcs,
                props_def_v,
                (el_bi, el_oi),
                &mut extra,
            ) {
                return None;
            }
            ctx.absorbed_ops.insert((pbi, poi));
            ctx.absorbed_ops.extend(extra);

            let mut seen_keys = BTreeSet::new();
            for pair in args.as_chunks::<2>().0 {
                let key_str = static_str_peeled(ctx.func, ctx.interns, &ctx.du.defs, pair[0])?;
                if !seen_keys.insert(key_str.clone()) {
                    return None;
                }
                if key_str == "children" {
                    children_val = Some((pair[1], pbi, poi));
                    continue;
                }
                let (slot_op, html_attr) = classify_template_prop_key(&key_str)?;
                let html_attr_owned = html_attr.to_owned();
                if let Some(s) = static_str_peeled(ctx.func, ctx.interns, &ctx.du.defs, pair[1]) {
                    if s.contains('\0') || s.contains('\r') {
                        return None;
                    }
                    static_props.push((key_str, TplStaticVal::Str(s)));
                } else if let Some(n) =
                    const_nonneg_u32_peeled(ctx.func, ctx.interns, &ctx.du.defs, pair[1])
                {
                    static_props.push((key_str, TplStaticVal::U32(n)));
                } else {
                    if ctx.slots.len() >= MAX_TPL_SLOTS {
                        return None;
                    }
                    if !slot_val_safe_at_root(
                        ctx.func,
                        ctx.interns,
                        ctx.du,
                        ctx.doms,
                        pair[1],
                        pbi,
                        poi,
                        ctx.root_bi,
                        ctx.root_oi,
                    ) {
                        return None;
                    }
                    let slot_idx = u32::try_from(ctx.slots.len()).ok()?;
                    let attr_opt = matches!(slot_op, TplSlotOp::Attr | TplSlotOp::EnumAttr)
                        .then_some(html_attr_owned);
                    ctx.slots.push((slot_op, attr_opt, pair[1]));
                    slot_bindings.push((slot_idx, key_str));
                }
            }
        }
    }

    let mut children: Vec<TplChild> = Vec::new();
    if let Some((ch_v, ch_cbi, ch_coi)) = children_val {
        if !is_null_or_undef_val(ctx.func, ctx.interns, &ctx.du.defs, ch_v) {
            if is_void_html_tag(&info.tag) {
                return None;
            }
            let items: Vec<(ValueId, RBlockId, usize)> = {
                let ch_def_v = peel_value_with_id_wrap(
                    ctx.func,
                    ctx.interns,
                    &ctx.du.defs,
                    ctx.table,
                    ctx.funcs,
                    ch_v,
                );
                let arr_opt = ctx.du.defs[ch_def_v].and_then(|(abi, aoi)| {
                    let aop = ctx.func.blocks[abi].op(aoi)?;
                    if call_host_intrinsic(aop, ctx.interns) == Some(HostIntrinsic::ArrLit) {
                        if let OpKind::Call { args, .. } = &aop.kind {
                            let mut extra = Vec::new();
                            if is_sole_consumer_of_val(
                                ctx.func,
                                ctx.interns,
                                ctx.du,
                                ctx.table,
                                ctx.funcs,
                                ch_def_v,
                                (ch_cbi, ch_coi),
                                &mut extra,
                            ) {
                                return Some((abi, aoi, extra, args.clone()));
                            }
                        }
                    }
                    None
                });
                if let Some((abi, aoi, extra, arr_args)) = arr_opt {
                    ctx.absorbed_ops.insert((abi, aoi));
                    ctx.absorbed_ops.extend(extra);
                    arr_args.into_iter().map(|a| (a, abi, aoi)).collect()
                } else {
                    vec![(ch_v, ch_cbi, ch_coi)]
                }
            };

            ctx.ancestors.push(info.tag.clone());
            for (item_v, item_cbi, item_coi) in items {
                if is_null_or_undef_val(ctx.func, ctx.interns, &ctx.du.defs, item_v) {
                    continue;
                }
                if let Some(s) = static_str_peeled(ctx.func, ctx.interns, &ctx.du.defs, item_v) {
                    if !parent_allows_text(&info.tag) || s.contains('\0') || s.contains('\r') {
                        ctx.ancestors.pop();
                        return None;
                    }
                    ctx.static_text_count += 1;
                    children.push(TplChild::StaticText(s));
                    continue;
                }

                let child_def_v = peel_value_with_id_wrap(
                    ctx.func,
                    ctx.interns,
                    &ctx.du.defs,
                    ctx.table,
                    ctx.funcs,
                    item_v,
                );
                let maybe_child_elem = ctx.du.defs[child_def_v].and_then(|(cbi, coi)| {
                    if (cbi, coi) == (ctx.root_bi, ctx.root_oi) {
                        return None;
                    }
                    let cop = ctx.func.blocks[cbi].op(coi)?;
                    let cinfo = match_host_element_op(
                        cop,
                        ctx.func,
                        ctx.interns,
                        &ctx.du.defs,
                        ctx.element_ctors,
                    )?;
                    Some((cbi, coi, cinfo.tag))
                });
                if let Some((cbi, coi, child_tag)) = maybe_child_elem {
                    if !is_html_template_nesting_safe(&info.tag, &child_tag, &ctx.ancestors) {
                        ctx.ancestors.pop();
                        return None;
                    }
                    if !ctx.doms.dominates(cbi, ctx.root_bi)
                        || (cbi == ctx.root_bi && coi >= ctx.root_oi)
                    {
                        ctx.ancestors.pop();
                        return None;
                    }
                    let mut ch_extra = Vec::new();
                    if !is_sole_consumer_of_val(
                        ctx.func,
                        ctx.interns,
                        ctx.du,
                        ctx.table,
                        ctx.funcs,
                        child_def_v,
                        (item_cbi, item_coi),
                        &mut ch_extra,
                    ) {
                        ctx.ancestors.pop();
                        return None;
                    }
                    ctx.absorbed_ops.extend(ch_extra);
                    let Some(sub) = match_static_subtree(ctx, cbi, coi, false) else {
                        ctx.ancestors.pop();
                        return None;
                    };
                    children.push(TplChild::Element(sub));
                    continue;
                }

                if is_provably_text_leaf(
                    ctx.func,
                    ctx.interns,
                    &ctx.du.defs,
                    ctx.table,
                    ctx.funcs,
                    item_v,
                    &mut BTreeSet::new(),
                    0,
                ) {
                    if !parent_allows_text(&info.tag)
                        || ctx.slots.len() >= MAX_TPL_SLOTS
                        || !slot_val_safe_at_root(
                            ctx.func,
                            ctx.interns,
                            ctx.du,
                            ctx.doms,
                            item_v,
                            item_cbi,
                            item_coi,
                            ctx.root_bi,
                            ctx.root_oi,
                        )
                    {
                        ctx.ancestors.pop();
                        return None;
                    }
                    let slot_idx = u32::try_from(ctx.slots.len()).ok()?;
                    ctx.slots.push((TplSlotOp::Text, None, item_v));
                    children.push(TplChild::TextSlot(slot_idx));
                    continue;
                }

                ctx.ancestors.pop();
                return None;
            }
            ctx.ancestors.pop();
        }
    }

    Some(TplNode {
        tag: info.tag,
        static_props,
        slot_bindings,
        children,
    })
}

fn audit_template_root_uses(
    func: &Func,
    interns: &Interns,
    du: &DefsAndUses,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    root_val: ValueId,
) -> bool {
    let mut stack = vec![root_val];
    let mut seen = BTreeSet::from([root_val]);

    while let Some(v) = stack.pop() {
        if du.term_uses[v] {
            let mut ok = true;
            for blk in &func.blocks {
                match &blk.term {
                    RTerm::Return(Some(rv)) if *rv == v => {}
                    RTerm::Throw(Some(rv)) if *rv == v => {
                        ok = false;
                    }
                    RTerm::Switch { scrut, .. } if *scrut == v => {
                        ok = false;
                    }
                    term => {
                        term.for_each_target(|t| {
                            for (pos, &arg) in t.args.iter().enumerate() {
                                if arg == v {
                                    if let Some(&p) = func.blocks[t.block].params.get(pos) {
                                        if seen.insert(p) {
                                            stack.push(p);
                                        }
                                    } else {
                                        ok = false;
                                    }
                                }
                            }
                        });
                    }
                }
            }
            if !ok {
                return false;
            }
        }

        for &(bi, oi) in &du.uses[v] {
            let Some(op) = func.blocks[bi].op(oi) else {
                return false;
            };
            match &op.kind {
                OpKind::Copy(_) | OpKind::Move(_) | OpKind::Cast { .. } => {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Aggregate { fields, .. } => {
                    let Some(r) = op.result else {
                        return false;
                    };
                    let single = single_non_zst_field(&interns.types, func.values[r].ty)
                        .and_then(|(f, _)| fields.get(f as usize))
                        .is_some_and(|&fv| fv == v);
                    if !single {
                        return false;
                    }
                    if seen.insert(r) {
                        stack.push(r);
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == v
                    && single_non_zst_field(&interns.types, func.values[*base].ty)
                        .is_some_and(|(f, _)| f == *field) =>
                {
                    if let Some(r) = op.result {
                        if seen.insert(r) {
                            stack.push(r);
                        }
                    }
                }
                OpKind::Drop { .. } => {}
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    ..
                } => {
                    if let Some(intr) = call_host_intrinsic(op, interns) {
                        match intr {
                            HostIntrinsic::Erase | HostIntrinsic::Read if args.len() == 1 => {
                                if let Some(r) = op.result {
                                    if seen.insert(r) {
                                        stack.push(r);
                                    }
                                }
                            }
                            HostIntrinsic::PropSet
                                if args.len() == 3
                                    && args[0] == v
                                    && args[2] != v
                                    && static_str_peeled(func, interns, &du.defs, args[1])
                                        .as_deref()
                                        == Some("key") => {}
                            HostIntrinsic::PropSet
                                if args.len() == 3
                                    && args[2] == v
                                    && args[0] != v
                                    && static_str_peeled(func, interns, &du.defs, args[1])
                                        .as_deref()
                                        == Some("children") => {}
                            HostIntrinsic::PropGet
                                if args.len() == 2
                                    && args[0] == v
                                    && static_str_peeled(func, interns, &du.defs, args[1])
                                        .as_deref()
                                        == Some("key") => {}
                            HostIntrinsic::ArrLit => {}
                            HostIntrinsic::ObjLit
                                if is_objlit_sole_children_val(
                                    func, interns, &du.defs, args, v,
                                ) => {}
                            HostIntrinsic::SlotSet if args.len() == 3 && args[2] == v => {}
                            HostIntrinsic::StrictEq
                            | HostIntrinsic::IsUndefined
                            | HostIntrinsic::IsNull => {}
                            HostIntrinsic::RawToJs if args.len() == 1 => {
                                if !op.result.is_some_and(|r| {
                                    is_used_only_in_memo_cache_stores(func, interns, du, r)
                                }) {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    } else if is_object_is_call(op, interns)
                        || (js_arg_method_name(op, interns).as_deref() == Some("set")
                            && args.len() == 3
                            && args[2] == v)
                        || (js_arg_method_name(op, interns).as_deref() == Some("push")
                            && args.len() == 2
                            && args[1] == v)
                        || ((matches!(
                            semantic,
                            CallSemantic::Standard(
                                StandardOperation::VecPush
                                    | StandardOperation::VecPushMut
                                    | StandardOperation::NativeVecPush
                                    | StandardOperation::NativeVecPushMut
                            )
                        ) || (matches!(semantic, CallSemantic::Ordinary)
                            && args.len() == 2
                            && is_mut_ref_to_vec(&interns.types, func.values[args[0]].ty)))
                            && args.len() == 2
                            && args[1] == v)
                    {
                        continue;
                    } else if matches!(semantic, CallSemantic::Ordinary)
                        && args.len() == 1
                        && args[0] == v
                        && matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .is_some_and(|cname| is_identity_wrapper_fn(table, funcs, cname))
                        )
                    {
                        if let Some(r) = op.result {
                            if seen.insert(r) {
                                stack.push(r);
                            }
                        }
                    } else {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

fn find_maximal_templates_in_func(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    element_ctors: &BTreeMap<JsName, ElementCtorSummary>,
) -> Vec<MatchedTemplate> {
    let du = build_defs_and_uses(func);
    let doms = Dominators::of(func);

    let mut candidates: Vec<MatchedTemplate> = Vec::new();
    for (bi, blk) in func.blocks.iter_enumerated() {
        if !doms.is_reachable(bi) {
            continue;
        }
        let plain_len = blk.plain_ops.len();
        for (oi, op) in blk.all_ops().enumerate() {
            let Some(root_val) = op.result else {
                continue;
            };
            let Some(root_info) = match_host_element_op(op, func, interns, &du.defs, element_ctors)
            else {
                continue;
            };
            let mut ctx = SubtreeMatchCtx {
                func,
                interns,
                du: &du,
                doms: &doms,
                table,
                funcs,
                element_ctors,
                root_bi: bi,
                root_oi: oi,
                ancestors: Vec::new(),
                host_nodes: 0,
                static_text_count: 0,
                slots: Vec::new(),
                absorbed_ops: BTreeSet::new(),
                absorbed_elem_ops: BTreeSet::new(),
            };
            let Some(root_tree) = match_static_subtree(&mut ctx, bi, oi, true) else {
                continue;
            };
            let profitable = ctx.host_nodes <= MAX_TPL_HOST_NODES
                && ctx.slots.len() <= MAX_TPL_SLOTS
                && (ctx.host_nodes >= 2 || !ctx.slots.is_empty() || ctx.static_text_count >= 1);
            if !profitable {
                continue;
            }
            if !audit_template_root_uses(func, interns, &du, table, funcs, root_val) {
                continue;
            }

            let mut html_str = String::new();
            build_template_html(&root_tree, &mut html_str);
            let slot_ops: Vec<TplSlotOp> = ctx.slots.iter().map(|(op, _, _)| *op).collect();
            let has_attr_slot = ctx.slots.iter().any(|(_, attr, _)| attr.is_some());
            let slot_attrs =
                has_attr_slot.then(|| ctx.slots.iter().map(|(_, attr, _)| attr.clone()).collect());
            let slot_vals: Vec<ValueId> = ctx.slots.iter().map(|(_, _, v)| *v).collect();
            let spec = CanonicalTemplateSpec {
                root_tag: root_tree.tag.clone(),
                html_str,
                slot_ops,
                slot_attrs,
                root_tree,
            };

            candidates.push(MatchedTemplate {
                root_block: bi,
                root_op_idx: oi,
                root_is_invoke: oi == plain_len,
                key_val: root_info.key,
                spec,
                slot_vals,
                host_nodes: ctx.host_nodes,
                absorbed_ops: ctx.absorbed_ops,
                absorbed_elem_ops: ctx.absorbed_elem_ops,
            });
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Prefer largest static trees first so maximal unabsorbed roots win deterministically.
    candidates.sort_by(|a, b| {
        b.host_nodes
            .cmp(&a.host_nodes)
            .then_with(|| a.root_block.cmp(&b.root_block))
            .then_with(|| a.root_op_idx.cmp(&b.root_op_idx))
    });

    let mut accepted = Vec::new();
    let mut claimed_ops: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    let mut claimed_elems: BTreeSet<(RBlockId, usize)> = BTreeSet::new();
    for cand in candidates {
        let root_loc = (cand.root_block, cand.root_op_idx);
        if claimed_elems.contains(&root_loc)
            || claimed_ops.contains(&root_loc)
            || !cand.absorbed_ops.is_disjoint(&claimed_ops)
        {
            continue;
        }
        claimed_ops.insert(root_loc);
        claimed_ops.extend(cand.absorbed_ops.iter().copied());
        claimed_elems.extend(cand.absorbed_elem_ops.iter().copied());
        accepted.push(cand);
    }
    accepted
}

fn intern_plain_method_desc(interns: &mut Interns, method_name: &str) -> BytesId {
    let encoded = Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: method_name.to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let body = encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("encoded descriptor starts with prefix");
    interns.intern_bytes(body.as_bytes())
}

fn rewrite_templates_in_func(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    fn_name: &JsName,
    runtime: &IslandRuntime,
    use_direct: bool,
    mut matches_with_ids: Vec<(MatchedTemplate, u32)>,
) -> bool {
    let Some(orig_interns) = table.get(fn_name).and_then(|it| it.jir.interns()) else {
        return false;
    };
    let Some(Ok(func_mut)) = funcs.get_mut(fn_name) else {
        return false;
    };

    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_rt_name = next_interns.intern_str(runtime.rt_name.as_str());
    let s_null = next_interns.intern_str(HostIntrinsic::Null.section_name());
    let method_bytes =
        intern_plain_method_desc(&mut next_interns, if use_direct { "d" } else { "t" });

    // Process in descending `(block, op_idx)` order so splicing ops never shifts earlier sites.
    matches_with_ids.sort_by(|(a, _), (b, _)| {
        b.root_block
            .cmp(&a.root_block)
            .then_with(|| b.root_op_idx.cmp(&a.root_op_idx))
    });

    let outcome = try_rewrite_func(
        func_mut,
        &next_interns.types,
        |candidate| {
            // Collect absorbed result ValueIds BEFORE any op-index shifting.
            let mut absorbed_vals: BTreeSet<ValueId> = BTreeSet::new();
            for (m, _) in &matches_with_ids {
                for &(abi, aoi) in &m.absorbed_ops {
                    if let Some(res) = candidate.blocks[abi].op(aoi).and_then(|op| op.result) {
                        absorbed_vals.insert(res);
                    }
                }
            }

            // Reuse an existing entry-block `dom_island_rt()` at index 0 if present, otherwise
            // prepend one and shift entry-block indices by +1.
            let existing_rt = candidate.blocks[RBlockId(0)]
                .plain_ops
                .first()
                .and_then(|op| match &op.kind {
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if args.is_empty()
                        && next_interns.str(*link_name) == Some(runtime.rt_name.as_str()) =>
                    {
                        op.result
                    }
                    _ => None,
                });

            let (rt_val, entry_shift) = if let Some(rv) = existing_rt {
                (rv, 0usize)
            } else {
                let entry_origin = candidate.blocks[RBlockId(0)]
                    .plain_ops
                    .first()
                    .map(|op| op.origin)
                    .or_else(|| {
                        candidate.blocks[RBlockId(0)]
                            .invoke_op()
                            .map(|op| op.origin)
                    })
                    .unwrap_or(OriginId(0));
                let rv = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, entry_origin);
                candidate.blocks[RBlockId(0)].plain_ops.insert(
                    0,
                    Op {
                        result: Some(rv),
                        origin: entry_origin,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: runtime.rt_item,
                                link_name: s_rt_name,
                            },
                            args: Vec::new(),
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    },
                );
                (rv, 1usize)
            };

            let mut dead_work: Vec<ValueId> = absorbed_vals.iter().copied().collect();

            for (m, tpl_id) in &matches_with_ids {
                let bi = m.root_block;
                let shift = if bi == RBlockId(0) { entry_shift } else { 0 };
                let oi = m.root_op_idx + shift;
                let (origin, orig_res) = {
                    let orig_op = candidate.blocks[bi].op(oi)?;
                    orig_op.kind.for_each_use(|u| dead_work.push(u));
                    (orig_op.origin, orig_op.result)
                };

                let mut setup_ops = Vec::with_capacity(3);
                let id_v = candidate.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
                setup_ops.push(Op {
                    result: Some(id_v),
                    origin,
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(*tpl_id),
                        bytes: 4,
                    }),
                });
                let key_v = if let Some(kv) = m.key_val {
                    kv
                } else {
                    let nv = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
                    setup_ops.push(host_marker_op(
                        Some(nv),
                        origin,
                        s_null,
                        ids.base.s_memo_synth,
                        Vec::new(),
                        221,
                    ));
                    nv
                };
                let slots_v = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
                setup_ops.push(host_marker_op(
                    Some(slots_v),
                    origin,
                    ids.s_arrlit,
                    ids.base.s_memo_synth,
                    m.slot_vals.clone(),
                    222,
                ));

                let call_op = Op {
                    result: orig_res,
                    origin,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: synthetic_def(220),
                                instantiation: 0,
                            },
                            link_name: ids.base.s_memo_synth,
                        },
                        args: vec![rt_val, id_v, key_v, slots_v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(method_bytes)),
                    },
                };

                let inserted_len = setup_ops.len();
                if m.root_is_invoke {
                    candidate.blocks[bi].plain_ops.extend(setup_ops);
                    let old_term =
                        std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
                    let RTerm::Invoke { normal, unwind, .. } = old_term else {
                        candidate.blocks[bi].term = old_term;
                        return None;
                    };
                    candidate.blocks[bi].term = RTerm::Invoke {
                        op: Box::new(
                            InvokeOp::try_from_op(call_op)
                                .expect("invariant: template method call op is throwing"),
                        ),
                        normal,
                        unwind,
                    };
                } else {
                    candidate.blocks[bi].plain_ops.splice(oi..oi, setup_ops);
                    candidate.blocks[bi].plain_ops[oi + inserted_len] = call_op;
                }
            }

            sweep_dead_template_ops(candidate, &next_interns, dead_work, &absorbed_vals);
            crate::opt::dce::cleanup::compact_values(candidate);
            Some(())
        },
        |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
    );

    if let TxOutcome::Committed { func: updated, .. } = outcome {
        if let Some(item) = table.get_mut(fn_name) {
            item.jir.use_interns(next_interns);
            add_item_ref(item, &runtime.rt_name);
        }
        *func_mut = updated;
        true
    } else {
        debug_assert!(
            false,
            "static template rewrite unexpectedly rolled back on `{fn_name}`"
        );
        false
    }
}

fn sweep_dead_template_ops(
    candidate: &mut Func,
    interns: &Interns,
    mut work: Vec<ValueId>,
    absorbed_vals: &BTreeSet<ValueId>,
) {
    let mut du_cur = build_defs_and_uses(candidate);
    while let Some(v) = work.pop() {
        if !du_cur.uses[v].is_empty() || du_cur.term_uses[v] {
            continue;
        }
        let Some((bi, oi)) = du_cur.defs[v] else {
            continue;
        };
        let Some(def_op) = candidate.blocks[bi].op(oi) else {
            continue;
        };
        let removable = absorbed_vals.contains(&v)
            || match &def_op.kind {
                OpKind::Const(_)
                | OpKind::Copy(_)
                | OpKind::Move(_)
                | OpKind::Cast { .. }
                | OpKind::Aggregate { .. }
                | OpKind::Field { .. } => true,
                OpKind::Call { .. } => matches!(
                    call_host_intrinsic(def_op, interns),
                    Some(
                        HostIntrinsic::ObjLit
                            | HostIntrinsic::ArrLit
                            | HostIntrinsic::Null
                            | HostIntrinsic::Undefined
                            | HostIntrinsic::Erase
                            | HostIntrinsic::Read
                    )
                ),
                _ => false,
            };
        if !removable {
            continue;
        }
        let mut operands = Vec::new();
        def_op.kind.for_each_use(|u| operands.push(u));
        if oi < candidate.blocks[bi].plain_ops.len() {
            candidate.blocks[bi].plain_ops.remove(oi);
        } else {
            let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
            if let RTerm::Invoke { normal, .. } = old_term {
                candidate.blocks[bi].term = RTerm::Goto(normal);
            } else {
                candidate.blocks[bi].term = old_term;
                continue;
            }
        }
        work.extend(operands);
        du_cur = build_defs_and_uses(candidate);
    }
}

fn collect_tpl_spec_strings(node: &TplNode, out: &mut BTreeSet<String>) {
    out.insert(node.tag.clone());
    for (k, v) in &node.static_props {
        out.insert(k.clone());
        if let TplStaticVal::Str(s) = v {
            out.insert(s.clone());
        }
    }
    for (_, k) in &node.slot_bindings {
        out.insert(k.clone());
    }
    for ch in &node.children {
        match ch {
            TplChild::TextSlot(_) => {}
            TplChild::StaticText(s) => {
                out.insert(s.clone());
            }
            TplChild::Element(sub) => collect_tpl_spec_strings(sub, out),
        }
    }
}

fn emit_tpl_node_ops(
    candidate: &mut Func,
    ids: &SynthIds,
    str_ids: &BTreeMap<String, StrId>,
    null_val: ValueId,
    node: &TplNode,
    origin: OriginId,
    ops: &mut Vec<Op>,
) -> ValueId {
    let emit_str = |cand: &mut Func, ops: &mut Vec<Op>, s: &str| -> ValueId {
        let v = cand.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(ConstTree::Str(str_ids[s])),
        });
        v
    };
    let emit_u32 = |cand: &mut Func, ops: &mut Vec<Op>, n: u32| -> ValueId {
        let v = cand.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(n),
                bytes: 4,
            }),
        });
        v
    };
    let emit_arr = |cand: &mut Func, ops: &mut Vec<Op>, elems: Vec<ValueId>| -> ValueId {
        let v = cand.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        ops.push(host_marker_op(
            Some(v),
            origin,
            ids.s_arrlit,
            ids.base.s_memo_synth,
            elems,
            230,
        ));
        v
    };

    let tag_v = emit_str(candidate, ops, &node.tag);
    let static_props_v = if node.static_props.is_empty() {
        null_val
    } else {
        let mut elems = Vec::with_capacity(node.static_props.len() * 2);
        for (k, v) in &node.static_props {
            elems.push(emit_str(candidate, ops, k));
            match v {
                TplStaticVal::Str(s) => elems.push(emit_str(candidate, ops, s)),
                TplStaticVal::U32(n) => elems.push(emit_u32(candidate, ops, *n)),
            }
        }
        emit_arr(candidate, ops, elems)
    };
    let slot_bindings_v = if node.slot_bindings.is_empty() {
        null_val
    } else {
        let mut elems = Vec::with_capacity(node.slot_bindings.len() * 2);
        for (idx, k) in &node.slot_bindings {
            elems.push(emit_u32(candidate, ops, *idx));
            elems.push(emit_str(candidate, ops, k));
        }
        emit_arr(candidate, ops, elems)
    };
    let children_v = if node.children.is_empty() {
        null_val
    } else {
        let mut elems = Vec::with_capacity(node.children.len());
        for ch in &node.children {
            match ch {
                TplChild::TextSlot(idx) => elems.push(emit_u32(candidate, ops, *idx)),
                TplChild::StaticText(s) => elems.push(emit_str(candidate, ops, s)),
                TplChild::Element(sub) => {
                    elems.push(emit_tpl_node_ops(
                        candidate, ids, str_ids, null_val, sub, origin, ops,
                    ));
                }
            }
        }
        emit_arr(candidate, ops, elems)
    };
    emit_arr(
        candidate,
        ops,
        vec![tag_v, static_props_v, slot_bindings_v, children_v],
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "emits the deduplicated [spec_0, spec_1, ...] ArrLit into dom_island_plugins slot 10"
)]
fn emit_tpl_specs_array_ops(
    candidate: &mut Func,
    ids: &SynthIds,
    s_null: StrId,
    str_ids: &BTreeMap<String, StrId>,
    specs: &[CanonicalTemplateSpec],
    slot10_ty: TypeId,
    slot10_carrier: Carrier,
    origin: OriginId,
    ops: &mut Vec<Op>,
) -> ValueId {
    let null_val = candidate.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
    ops.push(host_marker_op(
        Some(null_val),
        origin,
        s_null,
        ids.base.s_memo_synth,
        Vec::new(),
        231,
    ));

    let emit_str = |cand: &mut Func, ops: &mut Vec<Op>, s: &str| -> ValueId {
        let v = cand.push_value(ids.str_ref_ty, Carrier::Baseline, origin);
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(ConstTree::Str(str_ids[s])),
        });
        v
    };
    let emit_u32 = |cand: &mut Func, ops: &mut Vec<Op>, n: u32| -> ValueId {
        let v = cand.push_value(ids.base.u32_ty, Carrier::Baseline, origin);
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(ConstTree::Scalar {
                bits: u128::from(n),
                bytes: 4,
            }),
        });
        v
    };
    let emit_arr = |cand: &mut Func, ops: &mut Vec<Op>, elems: Vec<ValueId>| -> ValueId {
        let v = cand.push_value(ids.base.js_val_ty, Carrier::Baseline, origin);
        ops.push(host_marker_op(
            Some(v),
            origin,
            ids.s_arrlit,
            ids.base.s_memo_synth,
            elems,
            232,
        ));
        v
    };

    let mut spec_vals = Vec::with_capacity(specs.len());
    for spec in specs {
        let root_tag_v = emit_str(candidate, ops, &spec.root_tag);
        let html_v = emit_str(candidate, ops, &spec.html_str);
        let op_elems: Vec<ValueId> = spec
            .slot_ops
            .iter()
            .map(|&so| emit_u32(candidate, ops, so as u32))
            .collect();
        let ops_v = emit_arr(candidate, ops, op_elems);
        let attrs_v = match &spec.slot_attrs {
            None => null_val,
            Some(attrs) => {
                let elems: Vec<ValueId> = attrs
                    .iter()
                    .map(|a| match a {
                        Some(s) => emit_str(candidate, ops, s),
                        None => null_val,
                    })
                    .collect();
                emit_arr(candidate, ops, elems)
            }
        };
        let tree_v = emit_tpl_node_ops(
            candidate,
            ids,
            str_ids,
            null_val,
            &spec.root_tree,
            origin,
            ops,
        );
        spec_vals.push(emit_arr(
            candidate,
            ops,
            vec![root_tag_v, html_v, ops_v, attrs_v, tree_v],
        ));
    }

    let specs_arr_v = candidate.push_value(slot10_ty, slot10_carrier, origin);
    ops.push(host_marker_op(
        Some(specs_arr_v),
        origin,
        ids.s_arrlit,
        ids.base.s_memo_synth,
        spec_vals,
        233,
    ));
    specs_arr_v
}

// =================================================================================================
// Phase 4B: Linker-Driven Direct-DOM Runtime Plugin Slicing
// =================================================================================================

#[expect(
    clippy::too_many_arguments,
    reason = "aggregates fail-closed whole-program Direct-DOM plugin requirements across active island subgraphs"
)]
fn compute_island_plugin_needs(
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    active_live: &BTreeSet<JsName>,
    root_sites: &[RootCallSite],
    root_modes: &BTreeMap<JsName, IslandMode>,
    island_facts: &BTreeMap<JsName, IslandFacts>,
    local_scans: &BTreeMap<JsName, LocalFuncScan>,
    reg_sites: &[RegisteredComponentSite],
    dom_child_indices: &BTreeSet<usize>,
    runtime_fns: &BTreeSet<JsName>,
) -> Option<IslandPluginNeeds> {
    let mut needs = IslandPluginNeeds::default();
    let mut seen = BTreeSet::new();
    let mut work = Vec::new();
    let mut has_active_island = false;

    for site in root_sites {
        if !active_live.contains(&site.caller) {
            continue;
        }
        let Some(&mode) = root_modes.get(&site.body_name) else {
            continue;
        };
        if !matches!(mode, IslandMode::PureDom | IslandMode::HybridDom) {
            continue;
        }
        has_active_island = true;
        if mode == IslandMode::HybridDom {
            needs.portal = true;
        }
        if island_facts
            .get(&site.body_name)
            .is_none_or(|f| f.reads_context || f.provides_context)
        {
            needs.ctx = true;
        }
        for seed in [&site.body_name, &site.cb_fn_name] {
            if !runtime_fns.contains(seed) && seen.insert(seed.clone()) {
                work.push(seed.clone());
            }
        }
    }

    if !has_active_island {
        return None;
    }

    let mut reached_dom_child = false;
    while let Some(cur) = work.pop() {
        if matches!(funcs.get(&cur), Some(Err(_))) {
            return Some(IslandPluginNeeds::all());
        }
        if let Some(f) = island_facts.get(&cur) {
            if f.reads_context || f.provides_context {
                needs.ctx = true;
            }
        }
        let Some(scan) = local_scans.get(&cur) else {
            continue;
        };
        needs.merge(scan.local_plugins);
        for c in scan
            .direct_callees
            .iter()
            .chain(scan.box_or_memo_closures.iter())
            .chain(scan.indirect_callees.iter())
        {
            if !runtime_fns.contains(c) && seen.insert(c.clone()) {
                work.push(c.clone());
            }
        }
        for &site_idx in &scan.internal_comp_sites {
            if dom_child_indices.contains(&site_idx) {
                reached_dom_child = true;
                let comp_body = &reg_sites[site_idx].comp_body;
                if !runtime_fns.contains(comp_body) && seen.insert(comp_body.clone()) {
                    work.push(comp_body.clone());
                }
            }
        }
    }

    if reached_dom_child || !dom_child_indices.is_empty() {
        needs.child = true;
    }

    Some(needs)
}

fn slice_dom_island_plugins(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    plugin_site: &IslandPluginSite,
    needs: IslandPluginNeeds,
    tpl_specs: &[CanonicalTemplateSpec],
) -> bool {
    let desired_pruned: Vec<usize> = [
        (PLUGIN_SLOT_CTX, !needs.ctx),
        (PLUGIN_SLOT_PORTAL, !needs.portal),
        (PLUGIN_SLOT_EXTRA_HOOKS, !needs.extra_hooks),
        (PLUGIN_SLOT_CHILD, !needs.child),
        (PLUGIN_SLOT_SVG, !needs.svg),
        (PLUGIN_SLOT_STYLE, !needs.style),
        (PLUGIN_SLOT_BOOL_ATTR, !needs.bool_attr),
        (PLUGIN_SLOT_TPL_PLUGIN, !needs.tpl),
    ]
    .into_iter()
    .filter_map(|(slot, prune)| prune.then_some(slot))
    .collect();

    if desired_pruned.is_empty() && tpl_specs.is_empty() {
        return false;
    }

    let Some(orig_interns) = table
        .get(&plugin_site.fn_name)
        .and_then(|it| it.jir.interns())
    else {
        return false;
    };
    let mut next_interns = orig_interns.clone();
    let ids = ensure_synth_interns(&mut next_interns);
    let s_null = next_interns.intern_str(HostIntrinsic::Null.section_name());

    let mut str_ids: BTreeMap<String, StrId> = BTreeMap::new();
    if !tpl_specs.is_empty() {
        let mut all_strs = BTreeSet::new();
        for spec in tpl_specs {
            all_strs.insert(spec.root_tag.clone());
            all_strs.insert(spec.html_str.clone());
            if let Some(attrs) = &spec.slot_attrs {
                for a in attrs.iter().flatten() {
                    all_strs.insert(a.clone());
                }
            }
            collect_tpl_spec_strings(&spec.root_tree, &mut all_strs);
        }
        for s in all_strs {
            let sid = next_interns.intern_str(&s);
            str_ids.insert(s, sid);
        }
    }

    let Some(Ok(func_mut)) = funcs.get_mut(&plugin_site.fn_name) else {
        return false;
    };

    let mut removed_callees: BTreeSet<JsName> = BTreeSet::new();
    let outcome = try_rewrite_func(
        func_mut,
        &next_interns.types,
        |candidate| {
            let du = build_defs_and_uses(candidate);
            let (origin, slots_to_rewrite, slot10_info) = {
                let arr_op = candidate.blocks[plugin_site.block].op(plugin_site.op_idx)?;
                if call_host_intrinsic(arr_op, &next_interns) != Some(HostIntrinsic::ArrLit) {
                    return None;
                }
                let OpKind::Call { args, .. } = &arr_op.kind else {
                    return None;
                };
                if args.len() != PLUGIN_ARRAY_LEN {
                    return None;
                }
                let mut slots = Vec::new();
                for &slot in &desired_pruned {
                    let arg = args[slot];
                    let already_null = du.defs[peel_value(candidate, &next_interns, &du.defs, arg)]
                        .and_then(|(bi, oi)| candidate.blocks[bi].op(oi))
                        .is_some_and(|op| {
                            call_host_intrinsic(op, &next_interns) == Some(HostIntrinsic::Null)
                        });
                    if !already_null {
                        slots.push((
                            slot,
                            arg,
                            candidate.values[arg].ty,
                            candidate.values[arg].carrier,
                        ));
                    }
                }
                let s10 = (!tpl_specs.is_empty()).then(|| {
                    let a10 = args[PLUGIN_SLOT_TPL_SPECS];
                    (a10, candidate.values[a10].ty, candidate.values[a10].carrier)
                });
                (arr_op.origin, slots, s10)
            };

            if slots_to_rewrite.is_empty() && slot10_info.is_none() {
                return None;
            }

            // Allocate one `HostIntrinsic::Null` value per unique `(ty, carrier)` among pruned
            // slots and insert them directly before the `ArrLit`.
            let mut null_by_ty: BTreeMap<(TypeId, Carrier), ValueId> = BTreeMap::new();
            let mut inserted_ops = Vec::new();
            for &(_, _, ty, carrier) in &slots_to_rewrite {
                null_by_ty.entry((ty, carrier)).or_insert_with(|| {
                    let nv = candidate.push_value(ty, carrier, origin);
                    let salt = 210 + inserted_ops.len() as u64;
                    inserted_ops.push(host_marker_op(
                        Some(nv),
                        origin,
                        s_null,
                        ids.base.s_memo_synth,
                        Vec::new(),
                        salt,
                    ));
                    nv
                });
            }

            let new_slot10 = slot10_info.map(|(old_a10, ty10, carrier10)| {
                let specs_v = emit_tpl_specs_array_ops(
                    candidate,
                    &ids,
                    s_null,
                    &str_ids,
                    tpl_specs,
                    ty10,
                    carrier10,
                    origin,
                    &mut inserted_ops,
                );
                (old_a10, specs_v)
            });

            let inserted_len = inserted_ops.len();
            let insert_at = if plugin_site.is_invoke {
                candidate.blocks[plugin_site.block].plain_ops.len()
            } else {
                plugin_site.op_idx
            };
            candidate.blocks[plugin_site.block]
                .plain_ops
                .splice(insert_at..insert_at, inserted_ops);

            let mut old_args = Vec::with_capacity(slots_to_rewrite.len() + 1);
            if plugin_site.is_invoke {
                let old_term = std::mem::replace(
                    &mut candidate.blocks[plugin_site.block].term,
                    RTerm::Unreachable,
                );
                let RTerm::Invoke {
                    op: inv,
                    normal,
                    unwind,
                } = old_term
                else {
                    candidate.blocks[plugin_site.block].term = old_term;
                    return None;
                };
                let mut op = inv.into_op();
                let OpKind::Call { args, .. } = &mut op.kind else {
                    return None;
                };
                for &(slot, old_arg, ty, carrier) in &slots_to_rewrite {
                    args[slot] = null_by_ty[&(ty, carrier)];
                    old_args.push(old_arg);
                }
                if let Some((old_a10, specs_v)) = new_slot10 {
                    args[PLUGIN_SLOT_TPL_SPECS] = specs_v;
                    old_args.push(old_a10);
                }
                candidate.blocks[plugin_site.block].term = RTerm::Invoke {
                    op: Box::new(
                        InvokeOp::try_from_op(op)
                            .expect("invariant: rewritten plugins ArrLit is throwing"),
                    ),
                    normal,
                    unwind,
                };
            } else {
                let arr_op = &mut candidate.blocks[plugin_site.block].plain_ops
                    [plugin_site.op_idx + inserted_len];
                let OpKind::Call { args, .. } = &mut arr_op.kind else {
                    return None;
                };
                for &(slot, old_arg, ty, carrier) in &slots_to_rewrite {
                    args[slot] = null_by_ty[&(ty, carrier)];
                    old_args.push(old_arg);
                }
                if let Some((old_a10, specs_v)) = new_slot10 {
                    args[PLUGIN_SLOT_TPL_SPECS] = specs_v;
                    old_args.push(old_a10);
                }
            }

            sweep_dead_plugin_factory_ops(candidate, &next_interns, old_args, &mut removed_callees);

            crate::opt::dce::cleanup::compact_values(candidate);
            Some(())
        },
        |verified, _| witness::check_all(&[], verified, &next_interns.types).is_ok(),
    );

    let TxOutcome::Committed { func: updated, .. } = outcome else {
        return false;
    };

    let mut remaining_callees: BTreeSet<JsName> = BTreeSet::new();
    for blk in &updated.blocks {
        for op in blk.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } => {
                    if let Some(cname) = next_interns.str(*link_name) {
                        remaining_callees.insert(JsName::new(cname.to_owned()));
                    }
                }
                OpKind::Const(tree) => {
                    for_each_const_global_ref(tree, &next_interns, |target| {
                        remaining_callees.insert(JsName::new(target.to_owned()));
                    });
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(cname) = next_interns.str(target.link_name) {
                        remaining_callees.insert(JsName::new(cname.to_owned()));
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(item) = table.get_mut(&plugin_site.fn_name) {
        item.jir.use_interns(next_interns);
        for dead in &removed_callees {
            if !remaining_callees.contains(dead) {
                item.refs.remove(dead);
                if let Some(summary) = item.jir.summary_mut() {
                    summary.deps.retain(|d| d != dead);
                }
            }
        }
    }
    *func_mut = updated;
    true
}

fn sweep_dead_plugin_factory_ops(
    candidate: &mut Func,
    interns: &Interns,
    mut work: Vec<ValueId>,
    removed_callees: &mut BTreeSet<JsName>,
) {
    let mut du_cur = build_defs_and_uses(candidate);
    while let Some(v) = work.pop() {
        if !du_cur.uses[v].is_empty() || du_cur.term_uses[v] {
            continue;
        }
        let Some((bi, oi)) = du_cur.defs[v] else {
            continue;
        };
        let Some(def_op) = candidate.blocks[bi].op(oi) else {
            continue;
        };
        let (removable, direct_callee) = match &def_op.kind {
            OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Cast { .. }
            | OpKind::Aggregate { .. }
            | OpKind::Field { .. } => (true, None),
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic: CallSemantic::Ordinary,
                ..
            } if args.is_empty() => (
                true,
                interns.str(*link_name).map(|s| JsName::new(s.to_owned())),
            ),
            OpKind::Call {
                args,
                semantic: CallSemantic::Host(HostPayload::Block(_)),
                ..
            } if args.is_empty() => (true, None),
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(def_op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                (true, None)
            }
            OpKind::Call { args, .. }
                if call_host_intrinsic(def_op, interns) == Some(HostIntrinsic::Null)
                    && args.is_empty() =>
            {
                (true, None)
            }
            _ => (false, None),
        };
        if !removable {
            continue;
        }
        if let Some(callee_name) = direct_callee {
            removed_callees.insert(callee_name);
        }
        let mut operands = Vec::new();
        def_op.kind.for_each_use(|u| operands.push(u));
        if oi < candidate.blocks[bi].plain_ops.len() {
            candidate.blocks[bi].plain_ops.remove(oi);
        } else {
            let old_term = std::mem::replace(&mut candidate.blocks[bi].term, RTerm::Unreachable);
            if let RTerm::Invoke { normal, .. } = old_term {
                candidate.blocks[bi].term = RTerm::Goto(normal);
            } else {
                candidate.blocks[bi].term = old_term;
                continue;
            }
        }
        work.extend(operands);
        du_cur = build_defs_and_uses(candidate);
    }
}

// =================================================================================================
// Shared Predicates & Peeling Helpers
// =================================================================================================

fn supported_hook_method(op: &Op, interns: &Interns) -> Option<&'static str> {
    let desc = decode_extern_desc(op, interns)?;
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return None;
    };
    match (spec.as_str(), desc.name.as_str()) {
        ("react", "useState") => Some("us"),
        ("react", "useReducer") => Some("ur"),
        ("react", "useRef") => Some("uf"),
        ("react", "useMemo") => Some("um"),
        ("react", "useEffect") => Some("ue"),
        ("react", "useLayoutEffect") => Some("ul"),
        ("react", "useContext") => Some("ux"),
        ("react", "useId") => Some("ui"),
        ("react/compiler-runtime", "c") => Some("c"),
        _ => None,
    }
}

fn is_unsupported_hook_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    let JsOp::Call {
        root: BindingRoot::Module(spec),
        ..
    } = desc.op
    else {
        return false;
    };
    match (spec.as_str(), desc.name.as_str()) {
        ("react", "useSyncExternalStore" | "useTransition" | "useDeferredValue" | "use")
        | ("react-dom", "createPortal") => true,
        ("react", name) if is_react_hook_name(name) => supported_hook_method(op, interns).is_none(),
        _ => false,
    }
}

fn is_create_context_call(op: &Op, interns: &Interns) -> bool {
    let Some(desc) = decode_extern_desc(op, interns) else {
        return false;
    };
    matches!(
        desc.op,
        JsOp::Call {
            root: BindingRoot::Module(ref spec),
            ..
        } if spec.as_str() == "react" && desc.name == "createContext"
    )
}

fn is_error_or_suspense_op(op: &Op, interns: &Interns) -> bool {
    if let Some(desc) = decode_extern_desc(op, interns) {
        if matches!(
            desc.op,
            JsOp::Get {
                root: MemberRoot::Module(ref spec),
                ..
            } if spec.as_str() == "react" && matches!(desc.name.as_str(), "Suspense" | "Component")
        ) {
            return true;
        }
    }
    if let OpKind::Call { semantic, .. } = &op.kind {
        if let Some(HostPayload::Block(bytes_id)) = semantic.host_payload() {
            if let Some(text) = raw_block_text(interns, *bytes_id) {
                if text.contains("getDerivedStateFromError") || text.contains("componentDidCatch") {
                    return true;
                }
            }
        }
    }
    false
}

fn raw_block_text(interns: &Interns, bytes_id: BytesId) -> Option<String> {
    let text = std::str::from_utf8(interns.bytes(bytes_id)?).ok()?;
    Block::decode(text).ok().map(|b| b.text)
}

fn const_bool_val(
    func: &Func,
    table: &TypeTable,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> Option<bool> {
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[v] else {
            v = unique_block_param_arg(func, v)?;
            continue;
        };
        let op = func.blocks[bi].op(oi)?;
        match &op.kind {
            OpKind::Const(ConstTree::Scalar { bits, .. }) => {
                if matches!(
                    table.get(table.peeled(func.values[v].ty)).map(|d| &d.kind),
                    Some(TypeKind::Bool)
                ) {
                    return Some(*bits != 0);
                }
                return None;
            }
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Aggregate { fields, .. } => {
                let (f, _) = single_non_zst_field(table, func.values[v].ty)?;
                v = *fields.get(f as usize)?;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(table, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            _ => return None,
        }
    }
    None
}

fn peel_value(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..MAX_PEEL_DEPTH {
        let Some((bi, oi)) = defs[v] else {
            let Some(arg) = unique_block_param_arg(func, v) else {
                break;
            };
            v = arg;
            continue;
        };
        let Some(op) = func.blocks[bi].op(oi) else {
            break;
        };
        match &op.kind {
            OpKind::Copy(s) | OpKind::Move(s) | OpKind::Cast { v: s, .. } => v = *s,
            OpKind::Aggregate { fields, .. } => {
                let Some((f, _)) = single_non_zst_field(&interns.types, func.values[v].ty) else {
                    break;
                };
                let Some(&inner) = fields.get(f as usize) else {
                    break;
                };
                v = inner;
            }
            OpKind::Field {
                base,
                variant: None,
                field,
            } if single_non_zst_field(&interns.types, func.values[*base].ty)
                .is_some_and(|(f, _)| f == *field) =>
            {
                v = *base;
            }
            OpKind::Call { args, .. }
                if matches!(
                    call_host_intrinsic(op, interns),
                    Some(HostIntrinsic::Erase | HostIntrinsic::Read)
                ) && args.len() == 1 =>
            {
                v = args[0];
            }
            _ => break,
        }
    }
    v
}

fn static_str_peeled(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> Option<String> {
    let peeled = peel_value(func, interns, defs, v);
    let (bi, oi) = defs[peeled]?;
    let op = func.blocks[bi].op(oi)?;
    match &op.kind {
        OpKind::Const(ConstTree::Str(id)) => interns.str(*id).map(str::to_owned),
        OpKind::Const(ConstTree::Reference(inner)) => match inner.as_ref() {
            ConstTree::Str(id) => interns.str(*id).map(str::to_owned),
            _ => None,
        },
        _ => None,
    }
}

fn is_null_or_undef_val(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    v: ValueId,
) -> bool {
    let peeled = peel_value(func, interns, defs, v);
    let Some((bi, oi)) = defs[peeled] else {
        return false;
    };
    let Some(op) = func.blocks[bi].op(oi) else {
        return false;
    };
    matches!(
        call_host_intrinsic(op, interns),
        Some(HostIntrinsic::Null | HostIntrinsic::Undefined)
    )
}

/// Returns `true` when `ty` is guaranteed to hold a string value (`&str`, `str`, `String`),
/// which as a React element `type` can only ever be a host HTML/SVG tag string.
fn is_string_tag_ty(types: &TypeTable, ty: TypeId) -> bool {
    let peeled = types.peeled(ty);
    let Some(desc) = types.get(peeled) else {
        return false;
    };
    if desc.candidate() == RepresentationCandidate::String {
        return true;
    }
    match &desc.kind {
        mires_object::jir::types::TypeKind::Str => true,
        mires_object::jir::types::TypeKind::Reference { pointee, .. } => {
            types.get(types.peeled(*pointee)).is_some_and(|pd| {
                matches!(pd.kind, mires_object::jir::types::TypeKind::Str)
                    || pd.candidate() == RepresentationCandidate::String
            })
        }
        _ => false,
    }
}

/// Recognizes `clone_element_with_key(el, key)` (`ObjLit` whose `type` is `PropGet(raw, "type")`
/// and `props` is `PropGet(raw, "props")` on the same `raw` element).
fn is_element_clone_objlit(
    func: &Func,
    interns: &Interns,
    defs: &IndexVec<ValueId, Option<(RBlockId, usize)>>,
    rel: super::analysis::ReactElementObjLit,
) -> bool {
    let prop_get_base = |v: ValueId, expected_key: &str| -> Option<ValueId> {
        let p = peel_value(func, interns, defs, v);
        let (bi, oi) = defs[p]?;
        let op = func.blocks[bi].op(oi)?;
        if call_host_intrinsic(op, interns) != Some(HostIntrinsic::PropGet) {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        if args.len() == 2
            && static_str_peeled(func, interns, defs, args[1]).as_deref() == Some(expected_key)
        {
            Some(peel_value(func, interns, defs, args[0]))
        } else {
            None
        }
    };
    match (
        prop_get_base(rel.tag_or_comp, "type"),
        prop_get_base(rel.props, "props"),
    ) {
        (Some(b1), Some(b2)) => b1 == b2,
        _ => false,
    }
}

#[cfg(test)]
mod browser_only_tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_marker_abi::block::Block;
    use mires_marker_abi::descriptor::{
        BindingRoot, Descriptor, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
    };
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, Signature, Terminator,
    };
    use mires_object::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use mires_object::jir::types::{
        AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
        TransparentField, TypeDescriptor, TypeKind,
    };

    use crate::item::{AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo};
    use crate::jir::origin::OriginTable;
    use crate::jir::repr::{FuncBuilder, SwitchCase, ThrowingOpKind};
    use crate::lower::js::host::ItemEntry;

    use super::super::analysis::analyze_program;
    use super::*;

    const O: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const JS_VAL: TypeId = TypeId(4);
    const STR_TY: TypeId = TypeId(5);
    const REF_STR: TypeId = TypeId(6);

    fn mk_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn plain_js(id: TypeId, int: Option<IntFacts>) -> JsFacts {
        JsFacts {
            int,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn build_base_interns() -> Interns {
        let mut interns = Interns::new();
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: plain_js(UNIT, None),
        });
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: plain_js(BOOL, None),
        });
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                width: IntWidth::W32,
                signed: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(
                U32,
                Some(IntFacts {
                    width: IntWidth::W32,
                    signed: false,
                }),
            ),
        });
        interns.intern_type(TypeDescriptor {
            id: JS_VAL,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 50,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: STR_TY,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
            js: plain_js(STR_TY, None),
        });
        interns.intern_type(TypeDescriptor {
            id: REF_STR,
            name: None,
            kind: TypeKind::Reference {
                pointee: STR_TY,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: plain_js(REF_STR, None),
        });
        interns
    }

    struct MiniFixture {
        interns: Interns,
        table: BTreeMap<JsName, LinkItem>,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        live: BTreeSet<JsName>,
        items: ItemIndex,
        next_hash: u64,
        next_ty: u128,
        s_objlit: StrId,
        s_arrlit: StrId,
        s_propget: StrId,
        s_null: StrId,
        s_erase: StrId,
        s_read: StrId,
        s_once: StrId,
        s_callback1: StrId,
        s_typeof: StrId,
        s_type: StrId,
        s_key: StrId,
        s_ref: StrId,
        s_props: StrId,
        s_children: StrId,
        dispatch_id: ItemId,
        run_pure_id: ItemId,
        run_hybrid_id: ItemId,
        rt_id: ItemId,
        reg_raw_id: ItemId,
        plugins_id: ItemId,
    }

    impl MiniFixture {
        fn new(browser_dom_only: bool) -> Self {
            let mut interns = build_base_interns();
            let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
            let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
            let s_propget = interns.intern_str(HostIntrinsic::PropGet.section_name());
            let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
            let s_erase = interns.intern_str(HostIntrinsic::Erase.section_name());
            let s_read = interns.intern_str(HostIntrinsic::Read.section_name());
            let s_once = interns.intern_str(HostIntrinsic::Once.section_name());
            let s_callback1 = interns.intern_str(HostIntrinsic::Callback1.section_name());
            let s_typeof = interns.intern_str("$$typeof");
            let s_type = interns.intern_str("type");
            let s_key = interns.intern_str("key");
            let s_ref = interns.intern_str("ref");
            let s_props = interns.intern_str("props");
            let s_children = interns.intern_str("children");
            let mut fx = Self {
                interns,
                table: BTreeMap::new(),
                funcs: BTreeMap::new(),
                live: BTreeSet::new(),
                items: ItemIndex::new(),
                next_hash: 6000,
                next_ty: 600,
                s_objlit,
                s_arrlit,
                s_propget,
                s_null,
                s_erase,
                s_read,
                s_once,
                s_callback1,
                s_typeof,
                s_type,
                s_key,
                s_ref,
                s_props,
                s_children,
                dispatch_id: mk_id(9101),
                run_pure_id: mk_id(9102),
                run_hybrid_id: mk_id(9103),
                rt_id: mk_id(9104),
                reg_raw_id: mk_id(9105),
                plugins_id: mk_id(9106),
            };
            fx.install_runtime(browser_dom_only);
            fx
        }

        fn alloc_id(&mut self) -> ItemId {
            let h = self.next_hash;
            self.next_hash += 1;
            mk_id(h)
        }

        fn alloc_closure_ty(&mut self, item: ItemId) -> TypeId {
            let id = TypeId(self.next_ty);
            self.next_ty += 1;
            self.interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Closure {
                    def: item.definition,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::zst(),
                js: plain_js(id, None),
            });
            id
        }

        fn register_closure_item(&mut self, name: &str, ty: TypeId, def: DefinitionId) -> ItemId {
            let item = ItemId {
                definition: def,
                instantiation: ty.0,
            };
            self.items.insert(
                item,
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(1),
                    result: Some(JS_VAL),
                    arguments: vec![ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: true,
                    standard: None,
                },
            );
            item
        }

        fn extern_call_bytes(&mut self, module: &str, name: &str) -> BytesId {
            let encoded = Descriptor {
                op: JsOp::Call {
                    root: BindingRoot::Module(ModuleSpecifier::new(module).unwrap()),
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn extern_method_bytes(&mut self, name: &str) -> BytesId {
            let encoded = Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn block_bytes(&mut self, js: &str, slots: usize) -> BytesId {
            let encoded = Block {
                text: js.to_owned(),
                slots,
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::block::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn add_fn(&mut self, name: &str, id: ItemId, func: Func, refs: &[&str], exported: bool) {
            let verified = func
                .into_verified::<PreAbi>(&self.interns.types)
                .unwrap_or_else(|e| panic!("fixture fn `{name}` failed PreAbi verify: {e:?}"));
            let mut it_interns = self.interns.clone();
            let path_id = it_interns.intern_str("test.rs");
            let shared = Arc::new(it_interns);
            let body = Body::Function(FnBody {
                item: id,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: UNIT,
                },
                locals: IndexVec::new(),
                blocks: IndexVec::from(vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Return,
                }]),
            });
            let hash = crate::jir::summary::semantic_hash(&body, &shared);
            let physical = PhysicalSummary::of(&body, &shared.types, hash);
            let linkage = if exported {
                Linkage::exported(JsName::from(name))
            } else {
                Linkage::internal()
            };
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
                .with_hashes(hash, hash)
                .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
                .with_physical(physical)
                .with_linkage(linkage.clone())
                .with_class(ItemClass::AGGREGATE);
            let item = LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: refs.iter().map(|r| JsName::from(*r)).collect(),
                zombies: Vec::new(),
                linkage,
                debug_path: name.to_owned(),
                crate_name: "test".to_owned(),
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Unknown,
                synthesized: None,
                jir: LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), shared),
            };
            let js_name = JsName::from(name);
            self.table.insert(js_name.clone(), item);
            self.funcs.insert(js_name.clone(), Ok(verified));
            self.live.insert(js_name);
        }

        fn emit_marker(
            &self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            section: StrId,
            args: Vec<ValueId>,
            ret_ty: TypeId,
            salt: u64,
        ) -> ValueId {
            let def = synthetic_def(salt);
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def,
                            instantiation: 0,
                        },
                        link_name: section,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def,
                        helpers: Vec::new(),
                    }),
                },
                ret_ty,
                O,
            )
        }

        fn emit_extern(
            b: &mut FuncBuilder,
            bb: RBlockId,
            bytes: BytesId,
            link_name: StrId,
            args: Vec<ValueId>,
            salt: u64,
        ) -> ValueId {
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(salt),
                            instantiation: 0,
                        },
                        link_name,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                },
                JS_VAL,
                O,
            )
        }

        fn emit_direct(
            &self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            item: ItemId,
            link_name: StrId,
            args: Vec<ValueId>,
        ) -> ValueId {
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                JS_VAL,
                O,
            )
        }

        fn emit_host_el(
            &mut self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            tag: &str,
            children: Option<ValueId>,
        ) -> ValueId {
            let s_tag = self.interns.intern_str(tag);
            let tag_str = b.op(bb, OpKind::Const(ConstTree::Str(s_tag)), REF_STR, O);
            let erased_tag = self.emit_marker(b, bb, self.s_erase, vec![tag_str], JS_VAL, 801);
            let props = if let Some(ch) = children {
                let k_ch = b.op(
                    bb,
                    OpKind::Const(ConstTree::Str(self.s_children)),
                    REF_STR,
                    O,
                );
                self.emit_marker(b, bb, self.s_objlit, vec![k_ch, ch], JS_VAL, 802)
            } else {
                self.emit_marker(b, bb, self.s_objlit, vec![], JS_VAL, 803)
            };
            let null_v = self.emit_marker(b, bb, self.s_null, vec![], JS_VAL, 804);
            let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(self.s_typeof)), REF_STR, O);
            let k_type = b.op(bb, OpKind::Const(ConstTree::Str(self.s_type)), REF_STR, O);
            let k_key = b.op(bb, OpKind::Const(ConstTree::Str(self.s_key)), REF_STR, O);
            let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(self.s_ref)), REF_STR, O);
            let k_props = b.op(bb, OpKind::Const(ConstTree::Str(self.s_props)), REF_STR, O);
            self.emit_marker(
                b,
                bb,
                self.s_objlit,
                vec![
                    k_typeof, null_v, k_type, erased_tag, k_key, null_v, k_ref, null_v, k_props,
                    props,
                ],
                JS_VAL,
                805,
            )
        }

        fn emit_comp_el(&self, b: &mut FuncBuilder, bb: RBlockId, comp: ValueId) -> ValueId {
            let props = self.emit_marker(b, bb, self.s_objlit, vec![], JS_VAL, 806);
            let null_v = self.emit_marker(b, bb, self.s_null, vec![], JS_VAL, 807);
            let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(self.s_typeof)), REF_STR, O);
            let k_type = b.op(bb, OpKind::Const(ConstTree::Str(self.s_type)), REF_STR, O);
            let k_key = b.op(bb, OpKind::Const(ConstTree::Str(self.s_key)), REF_STR, O);
            let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(self.s_ref)), REF_STR, O);
            let k_props = b.op(bb, OpKind::Const(ConstTree::Str(self.s_props)), REF_STR, O);
            self.emit_marker(
                b,
                bb,
                self.s_objlit,
                vec![
                    k_typeof, null_v, k_type, comp, k_key, null_v, k_ref, null_v, k_props, props,
                ],
                JS_VAL,
                808,
            )
        }

        fn install_runtime(&mut self, browser_dom_only: bool) {
            let s_rt = self.interns.intern_str("rt_singleton");
            let s_pure = self.interns.intern_str("rt_run_pure");
            let s_hybrid = self.interns.intern_str("rt_run_hybrid");
            let s_call = self.interns.intern_str("call");
            let s_dispatch_marker = self.interns.intern_str(DISPATCH_MARKER_PROP);
            let s_browser_marker = self.interns.intern_str(BROWSER_ONLY_MARKER_PROP);
            let b_call = self.extern_method_bytes("call");
            let b_reg_block = self.block_bytes(
                "((fn,name,id)=>{fn.displayName=name;globalThis.__miresRefreshRegister(fn,id);return fn})",
                3,
            );

            {
                let mut b = FuncBuilder::new(
                    self.rt_id,
                    Signature {
                        abi: AbiSignature::default(),
                        arguments: vec![],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 810);
                b.terminate(e, RTerm::Return(Some(obj)));
                let f = b.finish();
                self.add_fn("rt_singleton", self.rt_id, f, &[], false);
            }

            for (name, id) in [
                ("rt_run_pure", self.run_pure_id),
                ("rt_run_hybrid", self.run_hybrid_id),
            ] {
                let mut b = FuncBuilder::new(
                    id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p0 = b.param(JS_VAL, O);
                let _p1 = b.param(JS_VAL, O);
                b.terminate(e, RTerm::Return(Some(p0)));
                let f = b.finish();
                self.add_fn(name, id, f, &[], false);
            }

            {
                let mut b = FuncBuilder::new(
                    self.dispatch_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 3,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL, U32],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw_props = b.param(JS_VAL, O);
                let render_fn = b.param(JS_VAL, O);
                let mode = b.param(U32, O);
                let b1 = b.block();
                let b2 = b.block();
                let b3 = b.block();
                let bdef = b.block();
                let mut cases = vec![
                    SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: b1,
                            args: vec![],
                        },
                    },
                    SwitchCase {
                        value: 2,
                        target: BlockTarget {
                            block: b2,
                            args: vec![],
                        },
                    },
                    SwitchCase {
                        value: 3,
                        target: BlockTarget {
                            block: b3,
                            args: vec![],
                        },
                    },
                ];
                if browser_dom_only {
                    let b4 = b.block();
                    cases.push(SwitchCase {
                        value: 4,
                        target: BlockTarget {
                            block: b4,
                            args: vec![],
                        },
                    });
                    let rt4 = self.emit_direct(&mut b, b4, self.rt_id, s_rt, vec![]);
                    let k4 = b.op(
                        b4,
                        OpKind::Const(ConstTree::Str(s_browser_marker)),
                        REF_STR,
                        O,
                    );
                    let r4 =
                        self.emit_marker(&mut b, b4, self.s_propget, vec![rt4, k4], JS_VAL, 811);
                    b.terminate(b4, RTerm::Return(Some(r4)));
                }
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: mode,
                        scrut_ty: U32,
                        cases,
                        default: BlockTarget {
                            block: bdef,
                            args: vec![],
                        },
                    },
                );
                let r1 = self.emit_direct(
                    &mut b,
                    b1,
                    self.run_pure_id,
                    s_pure,
                    vec![raw_props, render_fn],
                );
                b.terminate(b1, RTerm::Return(Some(r1)));
                let r2 = self.emit_direct(
                    &mut b,
                    b2,
                    self.run_hybrid_id,
                    s_hybrid,
                    vec![raw_props, render_fn],
                );
                b.terminate(b2, RTerm::Return(Some(r2)));
                let rt = self.emit_direct(&mut b, b3, self.rt_id, s_rt, vec![]);
                let k3 = b.op(
                    b3,
                    OpKind::Const(ConstTree::Str(s_dispatch_marker)),
                    REF_STR,
                    O,
                );
                let r3 = self.emit_marker(&mut b, b3, self.s_propget, vec![rt, k3], JS_VAL, 812);
                b.terminate(b3, RTerm::Return(Some(r3)));
                let null_v = self.emit_marker(&mut b, bdef, self.s_null, vec![], JS_VAL, 813);
                let rdef = Self::emit_extern(
                    &mut b,
                    bdef,
                    b_call,
                    s_call,
                    vec![render_fn, null_v, raw_props],
                    814,
                );
                b.terminate(bdef, RTerm::Return(Some(rdef)));
                let f = b.finish();
                self.add_fn(
                    "rt_dispatch",
                    self.dispatch_id,
                    f,
                    &["rt_run_pure", "rt_run_hybrid", "rt_singleton"],
                    false,
                );
            }

            {
                let mut b = FuncBuilder::new(
                    self.reg_raw_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 4,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, REF_STR, REF_STR, BOOL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let fn_p = b.param(JS_VAL, O);
                let name_p = b.param(REF_STR, O);
                let id_p = b.param(REF_STR, O);
                let _dom_eligible = b.param(BOOL, O);
                let res = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: synthetic_def(815),
                                instantiation: 0,
                            },
                            link_name: s_call,
                        },
                        args: vec![fn_p, name_p, id_p],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Block(b_reg_block)),
                    },
                    JS_VAL,
                    O,
                );
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn("rt_reg_raw", self.reg_raw_id, f, &[], false);
            }
        }

        fn add_exported_root_with_mode(
            &mut self,
            export_name: &str,
            body_name: &str,
            body_id: ItemId,
            dispatch_mode: u32,
        ) {
            let s_body = self.interns.intern_str(body_name);
            let s_dispatch = self.interns.intern_str("rt_dispatch");

            let cb_name = format!("{export_name}__cb");
            let cb_seed = self.alloc_id();
            let cb_ty = self.alloc_closure_ty(cb_seed);
            let cb_id = self.register_closure_item(&cb_name, cb_ty, cb_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    cb_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![cb_ty, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(cb_ty, O);
                let raw_props = b.param(JS_VAL, O);
                let res = self.emit_direct(&mut b, e, body_id, s_body, vec![raw_props]);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(&cb_name, cb_id, f, &[body_name], false);
            }

            let once_name = format!("{export_name}__once");
            let once_seed = self.alloc_id();
            let once_ty = self.alloc_closure_ty(once_seed);
            let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    once_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![once_ty],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(once_ty, O);
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
                let js_fn =
                    self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 820);
                b.terminate(e, RTerm::Return(Some(js_fn)));
                let f = b.finish();
                self.add_fn(&once_name, once_id, f, &[&cb_name], false);
            }

            let export_id = self.alloc_id();
            let mut b = FuncBuilder::new(
                export_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw_props = b.param(JS_VAL, O);
            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
            let body_fn = self.emit_marker(&mut b, e, self.s_once, vec![once_v], JS_VAL, 821);
            let mode_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(dispatch_mode),
                    bytes: 4,
                }),
                U32,
                O,
            );
            let res = self.emit_direct(
                &mut b,
                e,
                self.dispatch_id,
                s_dispatch,
                vec![raw_props, body_fn, mode_v],
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let f = b.finish();
            self.add_fn(
                export_name,
                export_id,
                f,
                &["rt_dispatch", &once_name],
                true,
            );
        }

        fn add_exported_root(&mut self, export_name: &str, body_name: &str, body_id: ItemId) {
            self.add_exported_root_with_mode(export_name, body_name, body_id, 0);
        }

        fn add_registered_child_with_eligibility(
            &mut self,
            child_name: &str,
            child_body_id: ItemId,
            dom_eligible: bool,
        ) -> TypeId {
            let s_child = self.interns.intern_str(child_name);
            let s_reg_raw = self.interns.intern_str("rt_reg_raw");
            let s_disp = self.interns.intern_str(child_name);

            let cb_name = format!("{child_name}__cb");
            let cb_seed = self.alloc_id();
            let cb_ty = self.alloc_closure_ty(cb_seed);
            let cb_id = self.register_closure_item(&cb_name, cb_ty, cb_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    cb_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![cb_ty, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(cb_ty, O);
                let raw_props = b.param(JS_VAL, O);
                let res = self.emit_direct(&mut b, e, child_body_id, s_child, vec![raw_props]);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(&cb_name, cb_id, f, &[child_name], false);
            }

            let once_name = format!("{child_name}__once");
            let once_seed = self.alloc_id();
            let once_ty = self.alloc_closure_ty(once_seed);
            let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    once_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![once_ty],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(once_ty, O);
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
                let js_fn =
                    self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 822);
                let n1 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
                let n2 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
                let elig = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(u8::from(dom_eligible)),
                        bytes: 1,
                    }),
                    BOOL,
                    O,
                );
                let reg = self.emit_direct(
                    &mut b,
                    e,
                    self.reg_raw_id,
                    s_reg_raw,
                    vec![js_fn, n1, n2, elig],
                );
                b.terminate(e, RTerm::Return(Some(reg)));
                let f = b.finish();
                self.add_fn(&once_name, once_id, f, &["rt_reg_raw", &cb_name], false);
            }
            once_ty
        }

        fn add_registered_child(&mut self, child_name: &str, child_body_id: ItemId) -> TypeId {
            self.add_registered_child_with_eligibility(child_name, child_body_id, true)
        }

        fn extern_get_module_bytes(&mut self, module: &str, name: &str) -> BytesId {
            let encoded = Descriptor {
                op: JsOp::Get {
                    root: MemberRoot::Module(ModuleSpecifier::new(module).unwrap()),
                    return_kind: ReturnKind::Plain,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn extern_global_call_bytes(&mut self, name: &str) -> BytesId {
            let encoded = Descriptor {
                op: JsOp::Call {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn emit_host_el_custom(
            &mut self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            tag_val: ValueId,
            props: ValueId,
            ref_val: Option<ValueId>,
        ) -> ValueId {
            let null_v = self.emit_marker(b, bb, self.s_null, vec![], JS_VAL, 804);
            let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(self.s_typeof)), REF_STR, O);
            let k_type = b.op(bb, OpKind::Const(ConstTree::Str(self.s_type)), REF_STR, O);
            let k_key = b.op(bb, OpKind::Const(ConstTree::Str(self.s_key)), REF_STR, O);
            let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(self.s_ref)), REF_STR, O);
            let k_props = b.op(bb, OpKind::Const(ConstTree::Str(self.s_props)), REF_STR, O);
            self.emit_marker(
                b,
                bb,
                self.s_objlit,
                vec![
                    k_typeof,
                    null_v,
                    k_type,
                    tag_val,
                    k_key,
                    null_v,
                    k_ref,
                    ref_val.unwrap_or(null_v),
                    k_props,
                    props,
                ],
                JS_VAL,
                805,
            )
        }

        fn install_plugins(&mut self, use_invoke: bool) {
            const FACTORY_NAMES: [&str; 9] = [
                "plug_ssr",
                "plug_ctx",
                "plug_portal",
                "plug_extra",
                "plug_child",
                "plug_svg",
                "plug_style",
                "plug_bool",
                "plug_tpl",
            ];
            let mut factory_ids = Vec::with_capacity(FACTORY_NAMES.len());
            let mut factory_strs = Vec::with_capacity(FACTORY_NAMES.len());
            for (idx, fname) in FACTORY_NAMES.iter().enumerate() {
                let fid = self.alloc_id();
                let s_fn = self.interns.intern_str(fname);
                let mut b = FuncBuilder::new(
                    fid,
                    Signature {
                        abi: AbiSignature::default(),
                        arguments: vec![],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let obj =
                    self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 860 + idx as u64);
                b.terminate(e, RTerm::Return(Some(obj)));
                let f = b.finish();
                self.add_fn(fname, fid, f, &[], false);
                factory_ids.push(fid);
                factory_strs.push(s_fn);
            }

            let s_marker = self.interns.intern_str(PLUGINS_MARKER_STR);
            {
                let mut b = FuncBuilder::new(
                    self.plugins_id,
                    Signature {
                        abi: AbiSignature::default(),
                        arguments: vec![],
                        result: JS_VAL,
                    },
                );
                let mut cur_bb = FuncBuilder::ENTRY;
                let m_str = b.op(cur_bb, OpKind::Const(ConstTree::Str(s_marker)), REF_STR, O);
                let m_erased =
                    self.emit_marker(&mut b, cur_bb, self.s_erase, vec![m_str], JS_VAL, 870);
                let mut arr_args = vec![m_erased];
                for (fid, s_fn) in factory_ids.into_iter().zip(factory_strs) {
                    if use_invoke {
                        let norm = b.block();
                        let unw = b.block();
                        let v = b.invoke_op(
                            cur_bb,
                            ThrowingOpKind::Call {
                                callee: RCallee::Direct {
                                    item: fid,
                                    link_name: s_fn,
                                },
                                args: vec![],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                            JS_VAL,
                            O,
                            BlockTarget {
                                block: norm,
                                args: vec![],
                            },
                            BlockTarget {
                                block: unw,
                                args: vec![],
                            },
                        );
                        b.terminate(unw, RTerm::Throw(None));
                        arr_args.push(v);
                        cur_bb = norm;
                    } else {
                        let v = self.emit_direct(&mut b, cur_bb, fid, s_fn, vec![]);
                        arr_args.push(v);
                    }
                }
                let specs_null = self.emit_marker(&mut b, cur_bb, self.s_null, vec![], JS_VAL, 872);
                arr_args.push(specs_null);
                let arr = self.emit_marker(&mut b, cur_bb, self.s_arrlit, arr_args, JS_VAL, 871);
                b.terminate(cur_bb, RTerm::Return(Some(arr)));
                let f = b.finish();
                self.add_fn("rt_plugins", self.plugins_id, f, &FACTORY_NAMES, false);
            }

            // Re-wire `rt_singleton` so `collect_runtime_fns` reaches `rt_plugins`.
            let s_plugins = self.interns.intern_str("rt_plugins");
            let mut b = FuncBuilder::new(
                self.rt_id,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: vec![],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _pl = self.emit_direct(&mut b, e, self.plugins_id, s_plugins, vec![]);
            let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 810);
            b.terminate(e, RTerm::Return(Some(obj)));
            let f = b.finish();
            self.add_fn("rt_singleton", self.rt_id, f, &["rt_plugins"], false);
        }

        fn sync_all_interns(&mut self) {
            for item in self.table.values_mut() {
                item.jir.use_interns(self.interns.clone());
            }
        }
    }

    fn count_hook_shapes(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        fn_name: &str,
        rt_method: &str,
    ) -> (usize, usize, usize) {
        let name = JsName::from(fn_name);
        let func = funcs[&name].as_ref().unwrap();
        let interns = table[&name].jir.interns().unwrap();
        let mut react_hooks = 0;
        let mut rt_methods = 0;
        let mut truthy_guards = 0;
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if supported_hook_method(op, interns).is_some() {
                    react_hooks += 1;
                }
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::Truthy) {
                    truthy_guards += 1;
                }
                if let Some(desc) = decode_extern_desc(op, interns) {
                    if matches!(
                        desc.op,
                        JsOp::Method {
                            root: MemberRoot::Argument,
                            ..
                        }
                    ) && desc.name == rt_method
                    {
                        rt_methods += 1;
                    }
                }
            }
        }
        (react_hooks, rt_methods, truthy_guards)
    }

    #[test]
    fn browser_dom_only_elides_rt_a_guards_only_for_island_exclusive_hooks() {
        for browser_only in [true, false] {
            let mut fx = MiniFixture::new(browser_only);
            let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
            let b_us = fx.extern_call_bytes("react", "useState");
            let b_um = fx.extern_call_bytes("react", "useMemo");
            let b_uf = fx.extern_call_bytes("react", "useRef");
            let b_ext_store = fx.extern_call_bytes("react", "useSyncExternalStore");
            let s_c = fx.interns.intern_str("c");
            let s_us = fx.interns.intern_str("useState");
            let s_um = fx.interns.intern_str("useMemo");
            let s_uf = fx.interns.intern_str("useRef");
            let s_ext = fx.interns.intern_str("useSyncExternalStore");
            let s_excl = fx.interns.intern_str("use_state_exclusive");
            let s_shared = fx.interns.intern_str("use_memo_shared");

            // 1. `use_state_exclusive` (uses Invoke with unwind edge; called ONLY by PureDom root)
            let excl_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    excl_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let init = b.param(JS_VAL, O);
                let norm = b.block();
                let unw = b.block();
                let res = b.invoke_op(
                    e,
                    ThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: synthetic_def(830),
                                instantiation: 0,
                            },
                            link_name: s_us,
                        },
                        args: vec![init],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(b_us)),
                    },
                    JS_VAL,
                    O,
                    BlockTarget {
                        block: norm,
                        args: vec![],
                    },
                    BlockTarget {
                        block: unw,
                        args: vec![],
                    },
                );
                b.terminate(norm, RTerm::Return(Some(res)));
                b.terminate(unw, RTerm::Throw(None));
                let f = b.finish();
                fx.add_fn("use_state_exclusive", excl_id, f, &[], false);
            }

            // 2. `use_memo_shared` (called by BOTH PureDom root AND DomChild -> must stay guarded!)
            let shared_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    shared_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let f_arg = b.param(JS_VAL, O);
                let res = MiniFixture::emit_extern(&mut b, e, b_um, s_um, vec![f_arg], 831);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                fx.add_fn("use_memo_shared", shared_id, f, &[], false);
            }

            // 3. `dom_child_body` (registered DomChild calling `useRef` + `use_memo_shared`)
            let child_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    child_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let _r = MiniFixture::emit_extern(&mut b, e, b_uf, s_uf, vec![raw], 832);
                let _m = fx.emit_direct(&mut b, e, shared_id, s_shared, vec![raw]);
                let el = fx.emit_host_el(&mut b, e, "span", None);
                b.terminate(e, RTerm::Return(Some(el)));
                let f = b.finish();
                fx.add_fn("dom_child_body", child_id, f, &["use_memo_shared"], false);
            }
            let child_once_ty = fx.add_registered_child("dom_child_body", child_id);

            // 4. `pure_root_body` (PureDom root calling `c(2)`, `use_state_exclusive`,
            //    `use_memo_shared`, and rendering `<dom_child_body />` inside `<div>`)
            let pure_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    pure_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let two = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    U32,
                    O,
                );
                let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 833);
                let _st = fx.emit_direct(&mut b, e, excl_id, s_excl, vec![raw]);
                let _m = fx.emit_direct(&mut b, e, shared_id, s_shared, vec![raw]);
                let child_once_v = b.op(e, OpKind::Const(ConstTree::Unit), child_once_ty, O);
                let child_comp =
                    fx.emit_marker(&mut b, e, fx.s_once, vec![child_once_v], JS_VAL, 834);
                let child_el = fx.emit_comp_el(&mut b, e, child_comp);
                let root_el = fx.emit_host_el(&mut b, e, "div", Some(child_el));
                b.terminate(e, RTerm::Return(Some(root_el)));
                let f = b.finish();
                fx.add_fn(
                    "pure_root_body",
                    pure_id,
                    f,
                    &[
                        "use_state_exclusive",
                        "use_memo_shared",
                        "dom_child_body__once",
                    ],
                    false,
                );
            }
            fx.add_exported_root("PureRoot", "pure_root_body", pure_id);

            // 5. `vdom_root_body` (VdomOnly due to unsupported `useSyncExternalStore`)
            let vdom_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    vdom_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let _s = MiniFixture::emit_extern(&mut b, e, b_ext_store, s_ext, vec![raw], 835);
                let el = fx.emit_host_el(&mut b, e, "p", None);
                b.terminate(e, RTerm::Return(Some(el)));
                let f = b.finish();
                fx.add_fn("vdom_root_body", vdom_id, f, &[], false);
            }
            fx.add_exported_root("VdomRoot", "vdom_root_body", vdom_id);

            fx.sync_all_interns();
            let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
            let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
            assert!(touched.contains(&JsName::from("pure_root_body")));
            assert!(touched.contains(&JsName::from("use_state_exclusive")));
            assert!(touched.contains(&JsName::from("use_memo_shared")));
            assert!(touched.contains(&JsName::from("dom_child_body")));

            // PureDom root body (`c(2)`): direct in browser-dom-only, guarded in default.
            let (orig_c, rt_c, guard_c) =
                count_hook_shapes(&fx.table, &fx.funcs, "pure_root_body", "c");
            assert_eq!(rt_c, 1);
            if browser_only {
                assert_eq!(orig_c, 0, "browser-dom-only must drop dead c(N) fallback");
                assert_eq!(
                    guard_c, 0,
                    "browser-dom-only must elide rt.a guard on PureRoot"
                );
            } else {
                assert_eq!(orig_c, 1);
                assert_eq!(guard_c, 1);
            }

            // Exclusive `Invoke` hook helper (`useState`): direct in browser-dom-only, guarded in default.
            let (orig_us, rt_us, guard_us) =
                count_hook_shapes(&fx.table, &fx.funcs, "use_state_exclusive", "us");
            assert_eq!(rt_us, 1);
            if browser_only {
                assert_eq!(
                    orig_us, 0,
                    "browser-dom-only must drop dead useState fallback"
                );
                assert_eq!(
                    guard_us, 0,
                    "browser-dom-only must elide rt.a guard on Invoke hook"
                );
                // Unwind edge must still be preserved on the Invoke terminator.
                let excl_fn = fx.funcs[&JsName::from("use_state_exclusive")]
                    .as_ref()
                    .unwrap();
                assert!(
                    excl_fn
                        .blocks
                        .iter()
                        .any(|blk| matches!(blk.term, RTerm::Invoke { .. })),
                    "direct Invoke hook rewrite must preserve RTerm::Invoke unwind edge"
                );
            } else {
                assert_eq!(orig_us, 1);
                assert_eq!(guard_us, 1);
            }

            // Registered `DomChild` component MUST stay guarded even in browser-dom-only (c.pass safety!).
            let (orig_uf, rt_uf, guard_uf) =
                count_hook_shapes(&fx.table, &fx.funcs, "dom_child_body", "uf");
            assert_eq!((orig_uf, rt_uf, guard_uf), (1, 1, 1));

            // Shared helper called by both PureDom root and DomChild MUST stay guarded!
            let (orig_um, rt_um, guard_um) =
                count_hook_shapes(&fx.table, &fx.funcs, "use_memo_shared", "um");
            assert_eq!((orig_um, rt_um, guard_um), (1, 1, 1));
        }
    }

    fn inspect_plugin_slots(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> ([bool; PLUGIN_ARRAY_LEN], BTreeSet<JsName>, BTreeSet<JsName>) {
        let pname = JsName::from("rt_plugins");
        let func = funcs[&pname].as_ref().unwrap();
        let interns = table[&pname].jir.interns().unwrap();
        let du = build_defs_and_uses(func);
        let mut null_slots = [false; PLUGIN_ARRAY_LEN];
        let mut found = false;
        let mut called_factories = BTreeSet::new();
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } = &op.kind
                {
                    if let Some(cname) = interns.str(*link_name) {
                        called_factories.insert(JsName::from(cname));
                    }
                }
                if is_plugins_arrlit_op(op, func, interns, &du.defs) {
                    let OpKind::Call { args, .. } = &op.kind else {
                        unreachable!();
                    };
                    for (slot, &arg) in args.iter().enumerate() {
                        let p = peel_value(func, interns, &du.defs, arg);
                        null_slots[slot] = du.defs[p]
                            .and_then(|(bi, oi)| func.blocks[bi].op(oi))
                            .is_some_and(|def_op| {
                                call_host_intrinsic(def_op, interns) == Some(HostIntrinsic::Null)
                            });
                    }
                    found = true;
                }
            }
        }
        assert!(found, "rt_plugins must retain its marker ArrLit");
        let item = &table[&pname];
        let summary_deps: BTreeSet<JsName> =
            item.jir.summary().unwrap().deps.iter().cloned().collect();
        assert_eq!(
            item.refs, summary_deps,
            "rt_plugins item.refs and summary.deps must stay synchronized"
        );
        (null_slots, item.refs.clone(), called_factories)
    }

    fn js_sig(arguments: Vec<TypeId>) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: u16::try_from(arguments.len()).unwrap(),
                ..AbiSignature::default()
            },
            arguments,
            result: JS_VAL,
        }
    }

    #[test]
    fn browser_dom_only_elides_rt_a_guards_on_real_exported_component_shape() {
        for browser_only in [true, false] {
            let mut fx = MiniFixture::new(browser_only);
            let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
            let b_us = fx.extern_call_bytes("react", "useState");
            let s_c = fx.interns.intern_str("c");
            let s_us = fx.interns.intern_str("useState");
            let s_body = fx.interns.intern_str("island_body_Counter");
            let s_dispatch = fx.interns.intern_str("rt_dispatch");

            // 1. Real hook body `island_body_Counter` calling `c(2)` + `useState`.
            let body_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let two = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    U32,
                    O,
                );
                let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 840);
                let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 841);
                let btn = fx.emit_host_el(&mut b, e, "button", None);
                let div = fx.emit_host_el(&mut b, e, "div", Some(btn));
                b.terminate(e, RTerm::Return(Some(div)));
                let f = b.finish();
                fx.add_fn("island_body_Counter", body_id, f, &[], false);
            }

            // 2. Live forwarding closure (`into_js_callback$closure_0`) calling `island_body_Counter`.
            let fwd_seed = fx.alloc_id();
            let fwd_ty = fx.alloc_closure_ty(fwd_seed);
            let fwd_id =
                fx.register_closure_item("into_js_callback__cb", fwd_ty, fwd_seed.definition);
            {
                let mut b = FuncBuilder::new(fwd_id, js_sig(vec![fwd_ty, JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let _env = b.param(fwd_ty, O);
                let raw = b.param(JS_VAL, O);
                let res = fx.emit_direct(&mut b, e, body_id, s_body, vec![raw]);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                fx.add_fn(
                    "into_js_callback__cb",
                    fwd_id,
                    f,
                    &["island_body_Counter"],
                    false,
                );
            }

            // 3. Dead post-inline leftover `closure_0_closure_0` with zero callers calling `island_body_Counter`.
            let dead_user_clos_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(dead_user_clos_id, js_sig(vec![JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let res = fx.emit_direct(&mut b, e, body_id, s_body, vec![raw]);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                fx.add_fn(
                    "dead_user_closure",
                    dead_user_clos_id,
                    f,
                    &["island_body_Counter"],
                    false,
                );
            }

            // 4. Dead post-inline leftover `into_js_callback` holding an untrusted `Callback1(fwd)`.
            let dead_into_cb_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(dead_into_cb_id, js_sig(vec![]));
                let e = FuncBuilder::ENTRY;
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), fwd_ty, O);
                let js_fn = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 842);
                b.terminate(e, RTerm::Return(Some(js_fn)));
                let f = b.finish();
                fx.add_fn(
                    "dead_into_js_callback",
                    dead_into_cb_id,
                    f,
                    &["into_js_callback__cb"],
                    false,
                );
            }

            // 4b. Unexecuted Rust `CallSemantic::Host` marker stub (`host_callback1_stub`) whose
            //     dead Rust body directly calls `island_body_Counter` and `into_js_callback__cb`.
            let stub_id = fx.alloc_id();
            let s_stub = fx.interns.intern_str("host_callback1_stub");
            let s_fwd = fx.interns.intern_str("into_js_callback__cb");
            {
                let mut b = FuncBuilder::new(stub_id, js_sig(vec![fwd_ty]));
                let e = FuncBuilder::ENTRY;
                let env = b.param(fwd_ty, O);
                let nv = fx.emit_marker(&mut b, e, fx.s_null, vec![], JS_VAL, 841);
                let _c1 = fx.emit_direct(&mut b, e, fwd_id, s_fwd, vec![env, nv]);
                let c2 = fx.emit_direct(&mut b, e, body_id, s_body, vec![nv]);
                b.terminate(e, RTerm::Return(Some(c2)));
                let f = b.finish();
                fx.add_fn(
                    "host_callback1_stub",
                    stub_id,
                    f,
                    &["into_js_callback__cb", "island_body_Counter"],
                    false,
                );
            }

            // 5. `Counter__once` emitting `Callback1(fwd)` (pointing at `host_callback1_stub` as
            //    its unexecuted `RCallee::Direct` stub) wrapped by `HostIntrinsic::Read`.
            let once_seed = fx.alloc_id();
            let once_ty = fx.alloc_closure_ty(once_seed);
            let once_id = fx.register_closure_item("Counter__once", once_ty, once_seed.definition);
            {
                let mut b = FuncBuilder::new(once_id, js_sig(vec![once_ty]));
                let e = FuncBuilder::ENTRY;
                let _env = b.param(once_ty, O);
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), fwd_ty, O);
                let cb = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: stub_id,
                            link_name: s_stub,
                        },
                        args: vec![clos_v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Marker {
                            section: fx.s_callback1,
                            def: stub_id.definition,
                            helpers: Vec::new(),
                        }),
                    },
                    JS_VAL,
                    O,
                );
                let read = fx.emit_marker(&mut b, e, fx.s_read, vec![cb], JS_VAL, 844);
                b.terminate(e, RTerm::Return(Some(read)));
                let f = b.finish();
                fx.add_fn(
                    "Counter__once",
                    once_id,
                    f,
                    &["host_callback1_stub", "into_js_callback__cb"],
                    false,
                );
            }

            // 6. Both exported `Counter` AND dead post-inline internal `___mires_export_Counter`
            //    call `Once(Counter__once)` -> `rt_dispatch(raw_props, body_fn, 0)`.
            for (name, exported) in [("Counter", true), ("___mires_export_Counter", false)] {
                let fid = fx.alloc_id();
                let mut b = FuncBuilder::new(fid, js_sig(vec![JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
                let body_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 845);
                let mode0 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                    U32,
                    O,
                );
                let res = fx.emit_direct(
                    &mut b,
                    e,
                    fx.dispatch_id,
                    s_dispatch,
                    vec![raw, body_fn, mode0],
                );
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                fx.add_fn(name, fid, f, &["rt_dispatch", "Counter__once"], exported);
            }

            fx.sync_all_interns();
            let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
            let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
            assert!(touched.contains(&JsName::from("island_body_Counter")));

            let (orig_c, rt_c, guard_c) =
                count_hook_shapes(&fx.table, &fx.funcs, "island_body_Counter", "c");
            let (orig_us, rt_us, guard_us) =
                count_hook_shapes(&fx.table, &fx.funcs, "island_body_Counter", "us");
            if browser_only {
                assert_eq!(
                    (orig_c, rt_c, guard_c),
                    (0, 1, 0),
                    "real exported component under browser-dom-only must emit direct rt.c without guard"
                );
                assert_eq!(
                    (orig_us, rt_us, guard_us),
                    (0, 1, 0),
                    "real exported component under browser-dom-only must emit direct rt.us without guard"
                );
            } else {
                // `count_hook_shapes` counts all React hooks and all `Truthy` guards in the body
                // (`c(2)` + `useState` = 2 hooks, 2 guards; 1 `rt.c` and 1 `rt.us`).
                assert_eq!((orig_c, rt_c, guard_c), (2, 1, 2));
                assert_eq!((orig_us, rt_us, guard_us), (2, 1, 2));
            }
        }
    }

    #[test]
    fn browser_dom_only_retains_rt_a_guard_when_exported_callback_leaks() {
        let mut fx = MiniFixture::new(true);
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_us = fx.interns.intern_str("useState");
        let s_body = fx.interns.intern_str("leaked_body");
        let s_dispatch = fx.interns.intern_str("rt_dispatch");

        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                body_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 846);
            let el = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(el)));
            let f = b.finish();
            fx.add_fn("leaked_body", body_id, f, &[], false);
        }

        let cb_seed = fx.alloc_id();
        let cb_ty = fx.alloc_closure_ty(cb_seed);
        let cb_id = fx.register_closure_item("leaked__cb", cb_ty, cb_seed.definition);
        {
            let mut b = FuncBuilder::new(
                cb_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![cb_ty, JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(cb_ty, O);
            let raw = b.param(JS_VAL, O);
            let res = fx.emit_direct(&mut b, e, body_id, s_body, vec![raw]);
            b.terminate(e, RTerm::Return(Some(res)));
            let f = b.finish();
            fx.add_fn("leaked__cb", cb_id, f, &["leaked_body"], false);
        }

        let once_seed = fx.alloc_id();
        let once_ty = fx.alloc_closure_ty(once_seed);
        let once_id = fx.register_closure_item("leaked__once", once_ty, once_seed.definition);
        {
            let mut b = FuncBuilder::new(
                once_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![once_ty],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(once_ty, O);
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
            let cb = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 847);
            b.terminate(e, RTerm::Return(Some(cb)));
            let f = b.finish();
            fx.add_fn("leaked__once", once_id, f, &["leaked__cb"], false);
        }

        // Exported root dispatching normally.
        let root_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                root_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
            let body_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 848);
            let mode0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            let res = fx.emit_direct(
                &mut b,
                e,
                fx.dispatch_id,
                s_dispatch,
                vec![raw, body_fn, mode0],
            );
            b.terminate(e, RTerm::Return(Some(res)));
            let f = b.finish();
            fx.add_fn(
                "SafeRoot",
                root_id,
                f,
                &["rt_dispatch", "leaked__once"],
                true,
            );
        }

        // Live exported escaper returning `Once(leaked__once)` directly!
        let esc_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                esc_id,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: vec![],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
            let leaked_fn = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 849);
            b.terminate(e, RTerm::Return(Some(leaked_fn)));
            let f = b.finish();
            fx.add_fn("EscapeCallback", esc_id, f, &["leaked__once"], true);
        }

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        let (orig_us, rt_us, guard_us) =
            count_hook_shapes(&fx.table, &fx.funcs, "leaked_body", "us");
        assert_eq!(
            (orig_us, rt_us, guard_us),
            (1, 1, 1),
            "leaked callback in live exported function must fail closed and retain rt.a guard"
        );
    }

    #[test]
    fn dom_island_plugins_prunes_unused_plugins_for_pure_html_use_state() {
        for use_invoke in [false, true] {
            let mut fx = MiniFixture::new(true);
            fx.install_plugins(use_invoke);
            let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
            let b_us = fx.extern_call_bytes("react", "useState");
            let s_c = fx.interns.intern_str("c");
            let s_us = fx.interns.intern_str("useState");
            let s_div = fx.interns.intern_str("div");
            let s_button = fx.interns.intern_str("button");
            let s_class = fx.interns.intern_str("className");
            let s_onclick = fx.interns.intern_str("onClick");

            let body_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    body_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let two = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits: 2, bytes: 4 }),
                    U32,
                    O,
                );
                let _cache = MiniFixture::emit_extern(&mut b, e, b_c, s_c, vec![two], 850);
                let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 851);

                let btn_tag = b.op(e, OpKind::Const(ConstTree::Str(s_button)), REF_STR, O);
                let btn_tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![btn_tag], JS_VAL, 852);
                let k_click = b.op(e, OpKind::Const(ConstTree::Str(s_onclick)), REF_STR, O);
                let btn_props =
                    fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_click, raw], JS_VAL, 853);
                let btn = fx.emit_host_el_custom(&mut b, e, btn_tag_e, btn_props, None);

                let div_tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                let div_tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![div_tag], JS_VAL, 854);
                let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
                let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
                let div_props = fx.emit_marker(
                    &mut b,
                    e,
                    fx.s_objlit,
                    vec![k_cls, raw, k_ch, btn],
                    JS_VAL,
                    855,
                );
                let div = fx.emit_host_el_custom(&mut b, e, div_tag_e, div_props, None);
                b.terminate(e, RTerm::Return(Some(div)));
                let f = b.finish();
                fx.add_fn("pure_counter_body", body_id, f, &[], false);
            }
            fx.add_exported_root("PureCounter", "pure_counter_body", body_id);

            fx.sync_all_interns();
            let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
            let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
            assert!(
                touched.contains(&JsName::from("rt_plugins")),
                "rt_plugins must be rewritten (use_invoke={use_invoke}); touched={touched:?}"
            );

            let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);
            assert_eq!(
                null_slots,
                [false, false, true, true, true, true, true, true, true, true, true],
                "all 8 optional slots (2..=9) and empty spec slot 10 must be Null while marker & SSR slot remain (use_invoke={use_invoke})"
            );
            let expected_live: BTreeSet<JsName> = [JsName::from("plug_ssr")].into_iter().collect();
            assert_eq!(
                refs, expected_live,
                "dead plugin factory refs must be removed from item.refs (use_invoke={use_invoke})"
            );
            assert_eq!(
                called, expected_live,
                "dead plugin factory calls must be swept from rt_plugins (use_invoke={use_invoke})"
            );
        }
    }

    #[derive(Clone, Copy)]
    enum PluginRetentionCase {
        DynamicPropsParam,
        SpreadObjectAssign,
        SvgTag,
        DynamicHostTag,
        StyleProp,
        BoolDisabled,
        BoolReadOnly,
        RefInProps,
        RefInElementObjLit,
        ExtraHook(&'static str),
        HybridDomPortal,
        UnknownDynamicElement,
        UseContextWithProvider,
        CreateContextProvider,
        DomChild,
        IdentityPropsWrapper,
        MutatingPropsWrapper,
    }

    #[test]
    fn dom_island_plugins_retains_required_plugins_fail_closed() {
        use PluginRetentionCase as Case;
        let cases: &[(Case, [bool; 7], &str)] = &[
            // [ctx, portal, extra_hooks, child, svg, style, bool_attr] -> true means RETAINED (not null)
            (
                Case::DynamicPropsParam,
                [false, false, true, false, false, true, true],
                "dynamic props param fails closed on extra_hooks/style/bool_attr",
            ),
            (
                Case::SpreadObjectAssign,
                [false, false, true, false, false, true, true],
                "Object.assign spread props fails closed on extra_hooks/style/bool_attr",
            ),
            (
                Case::SvgTag,
                [false, false, false, false, true, false, false],
                "<svg> retains svg plugin",
            ),
            (
                Case::DynamicHostTag,
                [false, false, false, false, true, false, false],
                "dynamic &str tag fails closed on svg plugin",
            ),
            (
                Case::StyleProp,
                [false, false, false, false, false, true, false],
                "style prop retains patch_style_fn",
            ),
            (
                Case::BoolDisabled,
                [false, false, false, false, false, false, true],
                "disabled prop retains patch_bool_attr_fn",
            ),
            (
                Case::BoolReadOnly,
                [false, false, false, false, false, false, true],
                "readOnly camelCase prop retains patch_bool_attr_fn",
            ),
            (
                Case::RefInProps,
                [false, false, true, false, false, false, false],
                "ref prop retains extra_hooks plugin",
            ),
            (
                Case::RefInElementObjLit,
                [false, false, true, false, false, false, false],
                "non-null element ObjLit ref retains extra_hooks plugin",
            ),
            (
                Case::ExtraHook("useEffect"),
                [false, false, true, false, false, false, false],
                "useEffect retains extra_hooks plugin even under browser-dom-only direct rewrite",
            ),
            (
                Case::ExtraHook("useLayoutEffect"),
                [false, false, true, false, false, false, false],
                "useLayoutEffect retains extra_hooks plugin",
            ),
            (
                Case::ExtraHook("useReducer"),
                [false, false, true, false, false, false, false],
                "useReducer retains extra_hooks plugin",
            ),
            (
                Case::ExtraHook("useRef"),
                [false, false, true, false, false, false, false],
                "useRef retains extra_hooks plugin",
            ),
            (
                Case::ExtraHook("useMemo"),
                [false, false, true, false, false, false, false],
                "useMemo retains extra_hooks plugin",
            ),
            (
                Case::ExtraHook("useId"),
                [false, false, true, false, false, false, false],
                "useId retains extra_hooks plugin",
            ),
            (
                Case::HybridDomPortal,
                [false, true, false, false, false, false, false],
                "HybridDom root with module-imported foreign comp retains portal plugin",
            ),
            (
                Case::UnknownDynamicElement,
                [true, true, false, false, true, false, false],
                "HybridDom root with unknown dynamic component type fails closed on ctx/portal/svg",
            ),
            (
                Case::UseContextWithProvider,
                [true, false, false, false, false, false, false],
                "PureDom root with createContext + useContext retains ctx plugin",
            ),
            (
                Case::CreateContextProvider,
                [true, false, false, false, false, false, false],
                "createContext retains ctx plugin",
            ),
            (
                Case::DomChild,
                [false, false, false, true, false, false, false],
                "registered DomChild retains child plugin",
            ),
            (
                Case::IdentityPropsWrapper,
                [false; 7],
                "pure 1-arg identity wrapper around ObjLit props prunes all optional plugins",
            ),
            (
                Case::MutatingPropsWrapper,
                [false, false, true, false, false, true, true],
                "non-identity props wrapper fails closed on extra_hooks/style/bool_attr",
            ),
        ];

        for &(case, expected_retained, label) in cases {
            run_plugin_retention_case(case, expected_retained, label);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "table-driven fixture builder covering all 22 fail-closed optional plugin retention cases"
    )]
    fn run_plugin_retention_case(
        case: PluginRetentionCase,
        expected_retained: [bool; 7],
        label: &str,
    ) {
        use PluginRetentionCase as Case;
        let mut fx = MiniFixture::new(true);
        fx.install_plugins(false);
        let s_div = fx.interns.intern_str("div");
        let body_id = fx.alloc_id();

        let mut extra_refs: Vec<&str> = Vec::new();
        let child_once_ty = if matches!(case, Case::DomChild) {
            let child_id = fx.alloc_id();
            let mut cb = FuncBuilder::new(
                child_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let ce = FuncBuilder::ENTRY;
            let _raw = cb.param(JS_VAL, O);
            let el = fx.emit_host_el(&mut cb, ce, "span", None);
            cb.terminate(ce, RTerm::Return(Some(el)));
            let cf = cb.finish();
            fx.add_fn("sub_child_body", child_id, cf, &[], false);
            extra_refs.push("sub_child_body__once");
            Some(fx.add_registered_child("sub_child_body", child_id))
        } else {
            None
        };

        let props_wrapper_id = match case {
            Case::IdentityPropsWrapper => {
                let wid = fx.alloc_id();
                let mut wb = FuncBuilder::new(
                    wid,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let we = FuncBuilder::ENTRY;
                let wp = wb.param(JS_VAL, O);
                let wcopy = wb.op(we, OpKind::Copy(wp), JS_VAL, O);
                wb.terminate(we, RTerm::Return(Some(wcopy)));
                fx.add_fn("props_id_wrap", wid, wb.finish(), &[], false);
                extra_refs.push("props_id_wrap");
                Some((wid, fx.interns.intern_str("props_id_wrap")))
            }
            Case::MutatingPropsWrapper => {
                let wid = fx.alloc_id();
                let mut wb = FuncBuilder::new(
                    wid,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let we = FuncBuilder::ENTRY;
                let wp = wb.param(JS_VAL, O);
                let s_propset = fx.interns.intern_str(HostIntrinsic::PropSet.section_name());
                let k = wb.op(we, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                let _ = fx.emit_marker(&mut wb, we, s_propset, vec![wp, k, wp], UNIT, 895);
                wb.terminate(we, RTerm::Return(Some(wp)));
                fx.add_fn("props_mut_wrap", wid, wb.finish(), &[], false);
                extra_refs.push("props_mut_wrap");
                Some((wid, fx.interns.intern_str("props_mut_wrap")))
            }
            _ => None,
        };

        let b_extra_hook = match case {
            Case::ExtraHook(h) => {
                Some((fx.extern_call_bytes("react", h), fx.interns.intern_str(h)))
            }
            Case::UseContextWithProvider => Some((
                fx.extern_call_bytes("react", "useContext"),
                fx.interns.intern_str("useContext"),
            )),
            Case::CreateContextProvider => Some((
                fx.extern_call_bytes("react", "createContext"),
                fx.interns.intern_str("createContext"),
            )),
            _ => None,
        };
        let b_create_ctx_pair = matches!(case, Case::UseContextWithProvider).then(|| {
            (
                fx.extern_call_bytes("react", "createContext"),
                fx.interns.intern_str("createContext"),
            )
        });
        let b_assign = matches!(case, Case::SpreadObjectAssign).then(|| {
            (
                fx.extern_global_call_bytes("Object.assign"),
                fx.interns.intern_str("assign"),
            )
        });
        let b_foreign = matches!(case, Case::HybridDomPortal).then(|| {
            (
                fx.extern_get_module_bytes("ext-pkg", "ForeignWidget"),
                fx.interns.intern_str("ForeignWidget"),
            )
        });
        let s_custom_prop = match case {
            Case::StyleProp => Some(fx.interns.intern_str("style")),
            Case::BoolDisabled => Some(fx.interns.intern_str("disabled")),
            Case::BoolReadOnly => Some(fx.interns.intern_str("readOnly")),
            Case::RefInProps => Some(fx.interns.intern_str("ref")),
            _ => None,
        };
        let s_svg = fx.interns.intern_str("svg");
        let b_dyn_tag = matches!(case, Case::DynamicHostTag).then(|| {
            (
                fx.extern_global_call_bytes("getTag"),
                fx.interns.intern_str("getTag"),
            )
        });

        {
            let mut b = FuncBuilder::new(
                body_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);

            if let Some((bytes, s_hook)) = b_extra_hook {
                let _ = MiniFixture::emit_extern(&mut b, e, bytes, s_hook, vec![raw], 880);
            }
            if let Some((bytes, s_cc)) = b_create_ctx_pair {
                let _ = MiniFixture::emit_extern(&mut b, e, bytes, s_cc, vec![raw], 879);
            }

            let root_el = match case {
                Case::DynamicPropsParam => {
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 881);
                    fx.emit_host_el_custom(&mut b, e, tag_e, raw, None)
                }
                Case::SpreadObjectAssign => {
                    let (bytes, s_asg) = b_assign.unwrap();
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 882);
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 883);
                    let _ =
                        MiniFixture::emit_extern(&mut b, e, bytes, s_asg, vec![props, raw], 884);
                    fx.emit_host_el_custom(&mut b, e, tag_e, props, None)
                }
                Case::SvgTag => {
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_svg)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 885);
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 886);
                    fx.emit_host_el_custom(&mut b, e, tag_e, props, None)
                }
                Case::DynamicHostTag => {
                    let (bytes, s_gt) = b_dyn_tag.unwrap();
                    let dyn_tag = b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: synthetic_def(887),
                                    instantiation: 0,
                                },
                                link_name: s_gt,
                            },
                            args: vec![raw],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
                        },
                        REF_STR,
                        O,
                    );
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![dyn_tag], JS_VAL, 887);
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 888);
                    fx.emit_host_el_custom(&mut b, e, tag_e, props, None)
                }
                Case::StyleProp | Case::BoolDisabled | Case::BoolReadOnly | Case::RefInProps => {
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 889);
                    let k = b.op(
                        e,
                        OpKind::Const(ConstTree::Str(s_custom_prop.unwrap())),
                        REF_STR,
                        O,
                    );
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k, raw], JS_VAL, 890);
                    fx.emit_host_el_custom(&mut b, e, tag_e, props, None)
                }
                Case::RefInElementObjLit => {
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 891);
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 892);
                    fx.emit_host_el_custom(&mut b, e, tag_e, props, Some(raw))
                }
                Case::HybridDomPortal => {
                    let (bytes, s_fg) = b_foreign.unwrap();
                    let fg_comp = MiniFixture::emit_extern(&mut b, e, bytes, s_fg, vec![], 893);
                    let fg_el = fx.emit_comp_el(&mut b, e, fg_comp);
                    let h1 = fx.emit_host_el(&mut b, e, "section", Some(fg_el));
                    let h2 = fx.emit_host_el(&mut b, e, "main", Some(h1));
                    fx.emit_host_el(&mut b, e, "div", Some(h2))
                }
                Case::UnknownDynamicElement => {
                    let fg_el = fx.emit_comp_el(&mut b, e, raw);
                    let h1 = fx.emit_host_el(&mut b, e, "section", Some(fg_el));
                    let h2 = fx.emit_host_el(&mut b, e, "main", Some(h1));
                    fx.emit_host_el(&mut b, e, "div", Some(h2))
                }
                Case::DomChild => {
                    let once_v = b.op(e, OpKind::Const(ConstTree::Unit), child_once_ty.unwrap(), O);
                    let child_comp =
                        fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 894);
                    let child_el = fx.emit_comp_el(&mut b, e, child_comp);
                    fx.emit_host_el(&mut b, e, "div", Some(child_el))
                }
                Case::IdentityPropsWrapper | Case::MutatingPropsWrapper => {
                    let (wid, s_wrap) = props_wrapper_id.unwrap();
                    let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), REF_STR, O);
                    let tag_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![tag], JS_VAL, 896);
                    let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 897);
                    let wrapped = b.op(
                        e,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: wid,
                                link_name: s_wrap,
                            },
                            args: vec![props],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        JS_VAL,
                        O,
                    );
                    fx.emit_host_el_custom(&mut b, e, tag_e, wrapped, None)
                }
                Case::ExtraHook(_) | Case::UseContextWithProvider | Case::CreateContextProvider => {
                    fx.emit_host_el(&mut b, e, "div", None)
                }
            };
            b.terminate(e, RTerm::Return(Some(root_el)));
            let f = b.finish();
            fx.add_fn("case_body", body_id, f, &extra_refs, false);
        }
        fx.add_exported_root("CaseRoot", "case_body", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
        let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);

        assert!(!null_slots[0], "{label}: marker slot 0 must stay");
        assert!(!null_slots[1], "{label}: SSR slot 1 must stay");
        let actual_retained: [bool; 7] = [
            !null_slots[PLUGIN_SLOT_CTX],
            !null_slots[PLUGIN_SLOT_PORTAL],
            !null_slots[PLUGIN_SLOT_EXTRA_HOOKS],
            !null_slots[PLUGIN_SLOT_CHILD],
            !null_slots[PLUGIN_SLOT_SVG],
            !null_slots[PLUGIN_SLOT_STYLE],
            !null_slots[PLUGIN_SLOT_BOOL_ATTR],
        ];
        assert_eq!(
                actual_retained, expected_retained,
                "{label}: plugin retention mismatch [ctx, portal, extra_hooks, child, svg, style, bool_attr]"
            );

        let opt_names = [
            "plug_ctx",
            "plug_portal",
            "plug_extra",
            "plug_child",
            "plug_svg",
            "plug_style",
            "plug_bool",
        ];
        let mut expected_factories: BTreeSet<JsName> =
            [JsName::from("plug_ssr")].into_iter().collect();
        for (name, &keep) in opt_names.iter().zip(&expected_retained) {
            if keep {
                expected_factories.insert(JsName::from(*name));
            }
        }
        assert!(
            null_slots[PLUGIN_SLOT_TPL_PLUGIN],
            "{label}: unused template plugin slot 9 must be pruned to Null"
        );
        assert!(
            null_slots[PLUGIN_SLOT_TPL_SPECS],
            "{label}: unused template specs slot 10 must remain Null"
        );
        assert_eq!(
            refs, expected_factories,
            "{label}: rt_plugins refs mismatch"
        );
        assert_eq!(
            called, expected_factories,
            "{label}: rt_plugins called factories mismatch"
        );
    }

    // -----------------------------------------------------------------------------------------
    // Phase 3 (Static DOM Templates) & Phase 4A (`render = "react"`) Unit Tests
    // -----------------------------------------------------------------------------------------

    fn alloc_js_string_ty(fx: &mut MiniFixture) -> TypeId {
        let id = TypeId(fx.next_ty);
        fx.next_ty += 1;
        fx.interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 51,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    boundary_kind: BoundaryKind::JsString,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField { field: 0, ty: U32 }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
        id
    }

    fn alloc_vec_ty(fx: &mut MiniFixture, elem_ty: TypeId) -> TypeId {
        let id = TypeId(fx.next_ty);
        fx.next_ty += 1;
        fx.interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 52,
                },
                args: vec![elem_ty],
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }],
                },
                meta: AdtMeta {
                    candidate: RepresentationCandidate::Vec,
                    boundary_kind: BoundaryKind::Vec,
                    ..AdtMeta::default()
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js: plain_js(id, None),
        });
        id
    }

    fn emit_keyed_host_el(
        fx: &mut MiniFixture,
        b: &mut FuncBuilder,
        bb: RBlockId,
        tag: &str,
        props: ValueId,
        key_val: Option<ValueId>,
    ) -> ValueId {
        let s_tag = fx.interns.intern_str(tag);
        let tag_str = b.op(bb, OpKind::Const(ConstTree::Str(s_tag)), REF_STR, O);
        let erased_tag = fx.emit_marker(b, bb, fx.s_erase, vec![tag_str], JS_VAL, 901);
        let null_v = fx.emit_marker(b, bb, fx.s_null, vec![], JS_VAL, 902);
        let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(fx.s_typeof)), REF_STR, O);
        let k_type = b.op(bb, OpKind::Const(ConstTree::Str(fx.s_type)), REF_STR, O);
        let k_key = b.op(bb, OpKind::Const(ConstTree::Str(fx.s_key)), REF_STR, O);
        let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(fx.s_ref)), REF_STR, O);
        let k_props = b.op(bb, OpKind::Const(ConstTree::Str(fx.s_props)), REF_STR, O);
        fx.emit_marker(
            b,
            bb,
            fx.s_objlit,
            vec![
                k_typeof,
                null_v,
                k_type,
                erased_tag,
                k_key,
                key_val.unwrap_or(null_v),
                k_ref,
                null_v,
                k_props,
                props,
            ],
            JS_VAL,
            903,
        )
    }

    fn count_tpl_calls_and_objlits(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        fn_name: &str,
    ) -> (usize, usize, usize) {
        let name = JsName::from(fn_name);
        let func = funcs[&name].as_ref().unwrap();
        let interns = table[&name].jir.interns().unwrap();
        let mut rt_t = 0usize;
        let mut rt_d = 0usize;
        let mut objlits = 0usize;
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if call_host_intrinsic(op, interns) == Some(HostIntrinsic::ObjLit) {
                    objlits += 1;
                }
                if let Some(desc) = decode_extern_desc(op, interns) {
                    if matches!(
                        desc.op,
                        JsOp::Method {
                            root: MemberRoot::Argument,
                            ..
                        }
                    ) {
                        if desc.name == "t" {
                            rt_t += 1;
                        } else if desc.name == "d" {
                            rt_d += 1;
                        }
                    }
                }
            }
        }
        (rt_t, rt_d, objlits)
    }

    /// Extracts synthesized `(root_tag, html_str, slot_ops, has_attrs)` tuples from `rt_plugins`
    /// slot 10.
    fn decode_injected_tpl_specs(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    ) -> Vec<(String, String, Vec<u32>, bool)> {
        let pname = JsName::from("rt_plugins");
        let func = funcs[&pname].as_ref().unwrap();
        let interns = table[&pname].jir.interns().unwrap();
        let du = build_defs_and_uses(func);
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if !is_plugins_arrlit_op(op, func, interns, &du.defs) {
                    continue;
                }
                let OpKind::Call { args, .. } = &op.kind else {
                    continue;
                };
                let s10 = peel_value(func, interns, &du.defs, args[PLUGIN_SLOT_TPL_SPECS]);
                let Some((sbi, soi)) = du.defs[s10] else {
                    return Vec::new();
                };
                let Some(s10_op) = func.blocks[sbi].op(soi) else {
                    return Vec::new();
                };
                if call_host_intrinsic(s10_op, interns) != Some(HostIntrinsic::ArrLit) {
                    return Vec::new();
                }
                let OpKind::Call {
                    args: spec_vals, ..
                } = &s10_op.kind
                else {
                    return Vec::new();
                };
                let mut out = Vec::new();
                for &sv in spec_vals {
                    let (bi, oi) = du.defs[sv].unwrap();
                    let sop = func.blocks[bi].op(oi).unwrap();
                    let OpKind::Call { args: sa, .. } = &sop.kind else {
                        panic!("spec entry must be ArrLit");
                    };
                    assert_eq!(sa.len(), 5, "spec must have 5 fields");
                    let root_tag = static_str_peeled(func, interns, &du.defs, sa[0]).unwrap();
                    let html_str = static_str_peeled(func, interns, &du.defs, sa[1]).unwrap();
                    let (obi, ooi) = du.defs[sa[2]].unwrap();
                    let OpKind::Call { args: op_args, .. } =
                        &func.blocks[obi].op(ooi).unwrap().kind
                    else {
                        panic!("slot_ops must be ArrLit");
                    };
                    let slot_ops: Vec<u32> = op_args
                        .iter()
                        .map(|&a| const_u32_val(func, &interns.types, &du.defs, a).unwrap() as u32)
                        .collect();
                    let has_attrs = !is_null_or_undef_val(func, interns, &du.defs, sa[3]);
                    out.push((root_tag, html_str, slot_ops, has_attrs));
                }
                return out;
            }
        }
        Vec::new()
    }

    #[test]
    fn static_template_synthesizes_multi_node_instrument_row() {
        for browser_only in [false, true] {
            let mut fx = MiniFixture::new(browser_only);
            fx.install_plugins(false);
            let js_str_ty = alloc_js_string_ty(&mut fx);
            let s_class = fx.interns.intern_str("className");
            let s_row_cls = fx.interns.intern_str("inst-row");
            let s_static_lbl = fx.interns.intern_str("USD");
            let s_get_sym = fx.interns.intern_str("getSym");
            let b_get_sym = fx.extern_global_call_bytes("getSym");

            let body_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);

                // Dynamic JsString text, dynamic u32 text, dynamic className + static text cell.
                let sym = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: synthetic_def(910),
                                instantiation: 0,
                            },
                            link_name: s_get_sym,
                        },
                        args: vec![raw],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(b_get_sym)),
                    },
                    js_str_ty,
                    O,
                );
                let sym_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![sym], JS_VAL, 911);
                let price_u32 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar { bits: 42, bytes: 4 }),
                    U32,
                    O,
                );
                let price_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![price_u32], JS_VAL, 912);
                let lbl_s = b.op(e, OpKind::Const(ConstTree::Str(s_static_lbl)), REF_STR, O);
                let lbl_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![lbl_s], JS_VAL, 913);

                let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
                let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
                let row_cls_v = b.op(e, OpKind::Const(ConstTree::Str(s_row_cls)), REF_STR, O);

                let p_td0 = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, sym_e], JS_VAL, 914);
                let td0 = emit_keyed_host_el(&mut fx, &mut b, e, "td", p_td0, None);

                let p_td1 = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, lbl_e], JS_VAL, 915);
                let td1 = emit_keyed_host_el(&mut fx, &mut b, e, "td", p_td1, None);

                let p_td2 = fx.emit_marker(
                    &mut b,
                    e,
                    fx.s_objlit,
                    vec![k_cls, raw, k_ch, price_e],
                    JS_VAL,
                    916,
                );
                let td2 = emit_keyed_host_el(&mut fx, &mut b, e, "td", p_td2, None);

                let cells =
                    fx.emit_marker(&mut b, e, fx.s_arrlit, vec![td0, td1, td2], JS_VAL, 917);
                let p_tr = fx.emit_marker(
                    &mut b,
                    e,
                    fx.s_objlit,
                    vec![k_cls, row_cls_v, k_ch, cells],
                    JS_VAL,
                    918,
                );
                let tr = emit_keyed_host_el(&mut fx, &mut b, e, "tr", p_tr, None);
                b.terminate(e, RTerm::Return(Some(tr)));
                fx.add_fn("instrument_row", body_id, b.finish(), &[], false);
            }
            fx.add_exported_root("InstrumentRow", "instrument_row", body_id);

            fx.sync_all_interns();
            let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
            let touched = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);
            assert!(touched.contains(&JsName::from("instrument_row")));
            assert!(touched.contains(&JsName::from("rt_plugins")));

            let (rt_t, rt_d, objlits) =
                count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "instrument_row");
            if browser_only {
                assert_eq!((rt_t, rt_d, objlits), (0, 1, 0));
            } else {
                assert_eq!((rt_t, rt_d, objlits), (1, 0, 0));
            }

            let (null_slots, refs, called) = inspect_plugin_slots(&fx.table, &fx.funcs);
            assert!(!null_slots[PLUGIN_SLOT_TPL_PLUGIN], "plug_tpl must stay");
            assert!(
                !null_slots[PLUGIN_SLOT_TPL_SPECS],
                "specs slot 10 must be populated"
            );
            assert!(refs.contains(&JsName::from("plug_tpl")));
            assert!(called.contains(&JsName::from("plug_tpl")));

            let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
            assert_eq!(specs.len(), 1);
            assert_eq!(specs[0].0, "tr");
            assert_eq!(
                specs[0].1,
                "<tr class=\"inst-row\"><td><!----></td><td>USD</td><td><!----></td></tr>"
            );
            assert_eq!(specs[0].2, vec![0, 1, 0]);
            assert!(!specs[0].3, "no Attr/EnumAttr slots -> slot_attrs is null");
        }
    }

    #[test]
    fn static_template_synthesizes_single_node_keyed_sheet_cell() {
        let mut fx = MiniFixture::new(false);
        fx.install_plugins(false);
        let s_class = fx.interns.intern_str("className");
        let s_cell_key = fx.interns.intern_str("c0");
        let s_data_col = fx.interns.intern_str("data-col");
        let s_html_for = fx.interns.intern_str("htmlFor");

        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let val_u32 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
                U32,
                O,
            );
            let val_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![val_u32], JS_VAL, 920);
            let k_cls = b.op(e, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
            let k_dc = b.op(e, OpKind::Const(ConstTree::Str(s_data_col)), REF_STR, O);
            let k_for = b.op(e, OpKind::Const(ConstTree::Str(s_html_for)), REF_STR, O);
            let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);
            let key_s = b.op(e, OpKind::Const(ConstTree::Str(s_cell_key)), REF_STR, O);
            let key_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![key_s], JS_VAL, 921);

            let props = fx.emit_marker(
                &mut b,
                e,
                fx.s_objlit,
                vec![k_cls, raw, k_dc, raw, k_for, raw, k_ch, val_e],
                JS_VAL,
                922,
            );
            let td = emit_keyed_host_el(&mut fx, &mut b, e, "td", props, Some(key_e));
            b.terminate(e, RTerm::Return(Some(td)));
            fx.add_fn("sheet_cell_body", body_id, b.finish(), &[], false);
        }
        fx.add_exported_root("SheetCell", "sheet_cell_body", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

        let (rt_t, rt_d, objlits) =
            count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "sheet_cell_body");
        assert_eq!((rt_t, rt_d, objlits), (1, 0, 0));

        let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].0, "td");
        assert_eq!(specs[0].1, "<td><!----></td>");
        assert_eq!(specs[0].2, vec![1, 3, 2, 0]);
        assert!(specs[0].3, "data-col and htmlFor require slot_attrs array");
    }

    #[test]
    fn static_template_synthesizes_mixed_dynamic_phi_and_static_text_line_token() {
        let mut fx = MiniFixture::new(true);
        fx.install_plugins(false);
        let js_str_ty = alloc_js_string_ty(&mut fx);
        let s_class = fx.interns.intern_str("className");
        let s_space = fx.interns.intern_str(" ");
        let s_esc = fx.interns.intern_str("escape_html_str");
        let b_esc = fx.extern_global_call_bytes("escape_html_str");

        // Simulates `ReactNode::text(word)` diamond phi `[escape_html_str(word): JsString, Erase(word): &str]`
        // alongside static `" "` in `<span key={k} className={cls}>{word}{" "}</span>`.
        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let b_ssr = b.block();
            let b_dom = b.block();
            let b_merge = b.block();
            let text_phi = b.block_param(b_merge, JS_VAL, O);

            let flag = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: b_ssr,
                            args: vec![],
                        },
                    }],
                    default: BlockTarget {
                        block: b_dom,
                        args: vec![],
                    },
                },
            );

            // SSR arm: returns JsString (BoundaryKind::JsString) erased to JsValue.
            let esc = b.op(
                b_ssr,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(930),
                            instantiation: 0,
                        },
                        link_name: s_esc,
                    },
                    args: vec![raw],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_esc)),
                },
                js_str_ty,
                O,
            );
            let esc_v = fx.emit_marker(&mut b, b_ssr, fx.s_erase, vec![esc], JS_VAL, 931);
            b.terminate(
                b_ssr,
                RTerm::Goto(BlockTarget {
                    block: b_merge,
                    args: vec![esc_v],
                }),
            );

            // DOM arm: returns &str constant erased to JsValue.
            let word_s = b.op(b_dom, OpKind::Const(ConstTree::Str(s_esc)), REF_STR, O);
            let word_v = fx.emit_marker(&mut b, b_dom, fx.s_erase, vec![word_s], JS_VAL, 932);
            b.terminate(
                b_dom,
                RTerm::Goto(BlockTarget {
                    block: b_merge,
                    args: vec![word_v],
                }),
            );

            // Merge: `<span key={raw} className={raw}>{text_phi}{" "}</span>`.
            let sp_s = b.op(b_merge, OpKind::Const(ConstTree::Str(s_space)), REF_STR, O);
            let sp_v = fx.emit_marker(&mut b, b_merge, fx.s_erase, vec![sp_s], JS_VAL, 933);
            let ch_arr = fx.emit_marker(
                &mut b,
                b_merge,
                fx.s_arrlit,
                vec![text_phi, sp_v],
                JS_VAL,
                934,
            );
            let k_cls = b.op(b_merge, OpKind::Const(ConstTree::Str(s_class)), REF_STR, O);
            let k_ch = b.op(
                b_merge,
                OpKind::Const(ConstTree::Str(fx.s_children)),
                REF_STR,
                O,
            );
            let props = fx.emit_marker(
                &mut b,
                b_merge,
                fx.s_objlit,
                vec![k_cls, raw, k_ch, ch_arr],
                JS_VAL,
                935,
            );
            let span = emit_keyed_host_el(&mut fx, &mut b, b_merge, "span", props, Some(raw));
            b.terminate(b_merge, RTerm::Return(Some(span)));
            fx.add_fn("line_token_body", body_id, b.finish(), &[], false);
        }
        fx.add_exported_root("LineToken", "line_token_body", body_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

        let (rt_t, rt_d, objlits) =
            count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "line_token_body");
        assert_eq!((rt_t, rt_d, objlits), (0, 1, 0));

        let specs = decode_injected_tpl_specs(&fx.table, &fx.funcs);
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].0, "span");
        assert_eq!(specs[0].1, "<span><!----> </span>");
        assert_eq!(specs[0].2, vec![1, 0]);
        assert!(!specs[0].3);
    }

    #[derive(Clone, Copy)]
    enum TemplateRejectCase {
        StyleProp,
        RefProp,
        OnClickProp,
        SvgTag,
        InputTag,
        BoolChild,
        VecElementChild,
        CloneElementWithKey,
        TableDirectTr,
        ParagraphWithDiv,
        NestedAnchor,
    }

    #[test]
    fn static_template_rejects_unsafe_shapes_fail_closed() {
        use TemplateRejectCase as Case;
        let cases = [
            (Case::StyleProp, "style prop"),
            (Case::RefProp, "ref prop"),
            (Case::OnClickProp, "onClick event handler"),
            (Case::SvgTag, "<svg> tag"),
            (Case::InputTag, "<input> tag"),
            (Case::BoolChild, "bool child"),
            (Case::VecElementChild, "Vec<Element> child"),
            (Case::CloneElementWithKey, "clone_element_with_key PropGet"),
            (Case::TableDirectTr, "<table><tr> nesting"),
            (Case::ParagraphWithDiv, "<p><div> nesting"),
            (Case::NestedAnchor, "<a><a> nesting"),
        ];

        for (case, label) in cases {
            let mut fx = MiniFixture::new(true);
            fx.install_plugins(false);
            let vec_el_ty = alloc_vec_ty(&mut fx, JS_VAL);
            let s_hi = fx.interns.intern_str("hi");
            let s_style = fx.interns.intern_str("style");
            let s_onclick = fx.interns.intern_str("onClick");
            let s_mk_vec = fx.interns.intern_str("mkVec");
            let b_mk_vec = fx.extern_global_call_bytes("mkVec");

            let body_id = fx.alloc_id();
            {
                let mut b = FuncBuilder::new(body_id, js_sig(vec![JS_VAL]));
                let e = FuncBuilder::ENTRY;
                let raw = b.param(JS_VAL, O);
                let hi_s = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
                let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi_s], JS_VAL, 940);
                let k_ch = b.op(e, OpKind::Const(ConstTree::Str(fx.s_children)), REF_STR, O);

                let root_el = match case {
                    Case::StyleProp => {
                        let k_st = b.op(e, OpKind::Const(ConstTree::Str(s_style)), REF_STR, O);
                        let p = fx.emit_marker(
                            &mut b,
                            e,
                            fx.s_objlit,
                            vec![k_st, raw, k_ch, hi_e],
                            JS_VAL,
                            941,
                        );
                        emit_keyed_host_el(&mut fx, &mut b, e, "div", p, None)
                    }
                    Case::RefProp => {
                        let k_rf = b.op(e, OpKind::Const(ConstTree::Str(fx.s_ref)), REF_STR, O);
                        let p = fx.emit_marker(
                            &mut b,
                            e,
                            fx.s_objlit,
                            vec![k_rf, raw, k_ch, hi_e],
                            JS_VAL,
                            942,
                        );
                        emit_keyed_host_el(&mut fx, &mut b, e, "div", p, None)
                    }
                    Case::OnClickProp => {
                        let k_oc = b.op(e, OpKind::Const(ConstTree::Str(s_onclick)), REF_STR, O);
                        let p = fx.emit_marker(
                            &mut b,
                            e,
                            fx.s_objlit,
                            vec![k_oc, raw, k_ch, hi_e],
                            JS_VAL,
                            943,
                        );
                        emit_keyed_host_el(&mut fx, &mut b, e, "button", p, None)
                    }
                    Case::SvgTag => {
                        let p =
                            fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 944);
                        emit_keyed_host_el(&mut fx, &mut b, e, "svg", p, None)
                    }
                    Case::InputTag => {
                        let p =
                            fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 945);
                        emit_keyed_host_el(&mut fx, &mut b, e, "input", p, None)
                    }
                    Case::BoolChild => {
                        let bv = b.op(
                            e,
                            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
                            BOOL,
                            O,
                        );
                        let be = fx.emit_marker(&mut b, e, fx.s_erase, vec![bv], JS_VAL, 946);
                        let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, be], JS_VAL, 947);
                        emit_keyed_host_el(&mut fx, &mut b, e, "span", p, None)
                    }
                    Case::VecElementChild => {
                        let vec_v = b.op(
                            e,
                            OpKind::Call {
                                callee: RCallee::Direct {
                                    item: ItemId {
                                        definition: synthetic_def(948),
                                        instantiation: 0,
                                    },
                                    link_name: s_mk_vec,
                                },
                                args: vec![raw],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Host(HostPayload::Extern(b_mk_vec)),
                            },
                            vec_el_ty,
                            O,
                        );
                        let ve = fx.emit_marker(&mut b, e, fx.s_erase, vec![vec_v], JS_VAL, 949);
                        let p = fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, ve], JS_VAL, 950);
                        emit_keyed_host_el(&mut fx, &mut b, e, "div", p, None)
                    }
                    Case::CloneElementWithKey => {
                        let p =
                            fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, hi_e], JS_VAL, 951);
                        let orig = emit_keyed_host_el(&mut fx, &mut b, e, "span", p, None);
                        let k_to = b.op(e, OpKind::Const(ConstTree::Str(fx.s_typeof)), REF_STR, O);
                        let k_ty = b.op(e, OpKind::Const(ConstTree::Str(fx.s_type)), REF_STR, O);
                        let k_ky = b.op(e, OpKind::Const(ConstTree::Str(fx.s_key)), REF_STR, O);
                        let k_rf = b.op(e, OpKind::Const(ConstTree::Str(fx.s_ref)), REF_STR, O);
                        let k_pr = b.op(e, OpKind::Const(ConstTree::Str(fx.s_props)), REF_STR, O);
                        let g_to =
                            fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_to], JS_VAL, 952);
                        let g_ty =
                            fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_ty], JS_VAL, 953);
                        let g_rf =
                            fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_rf], JS_VAL, 954);
                        let g_pr =
                            fx.emit_marker(&mut b, e, fx.s_propget, vec![orig, k_pr], JS_VAL, 955);
                        fx.emit_marker(
                            &mut b,
                            e,
                            fx.s_objlit,
                            vec![k_to, g_to, k_ty, g_ty, k_ky, raw, k_rf, g_rf, k_pr, g_pr],
                            JS_VAL,
                            956,
                        )
                    }
                    Case::TableDirectTr => {
                        let p_tr = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 957);
                        let tr = emit_keyed_host_el(&mut fx, &mut b, e, "tr", p_tr, None);
                        let p_tb =
                            fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, tr], JS_VAL, 958);
                        emit_keyed_host_el(&mut fx, &mut b, e, "table", p_tb, None)
                    }
                    Case::ParagraphWithDiv => {
                        let p_d = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 959);
                        let div = emit_keyed_host_el(&mut fx, &mut b, e, "div", p_d, None);
                        let p_p =
                            fx.emit_marker(&mut b, e, fx.s_objlit, vec![k_ch, div], JS_VAL, 960);
                        emit_keyed_host_el(&mut fx, &mut b, e, "p", p_p, None)
                    }
                    Case::NestedAnchor => {
                        let p_in = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 961);
                        let inner_a = emit_keyed_host_el(&mut fx, &mut b, e, "a", p_in, None);
                        let p_out = fx.emit_marker(
                            &mut b,
                            e,
                            fx.s_objlit,
                            vec![k_ch, inner_a],
                            JS_VAL,
                            962,
                        );
                        emit_keyed_host_el(&mut fx, &mut b, e, "a", p_out, None)
                    }
                };
                b.terminate(e, RTerm::Return(Some(root_el)));
                fx.add_fn("reject_body", body_id, b.finish(), &[], false);
            }
            fx.add_exported_root("RejectRoot", "reject_body", body_id);

            fx.sync_all_interns();
            let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
            let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

            let (rt_t, rt_d, _) = count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "reject_body");
            assert_eq!(
                (rt_t, rt_d),
                (0, 0),
                "{label}: unsafe template shape must fail closed"
            );
            let (null_slots, _, _) = inspect_plugin_slots(&fx.table, &fx.funcs);
            assert!(
                null_slots[PLUGIN_SLOT_TPL_PLUGIN],
                "{label}: plug_tpl must be pruned when 0 templates synthesized"
            );
            assert!(
                null_slots[PLUGIN_SLOT_TPL_SPECS],
                "{label}: specs slot 10 must remain Null"
            );
        }
    }

    #[test]
    fn render_react_opt_out_forces_vdom_only_root_and_foreign_internal_child() {
        let mut fx = MiniFixture::new(true);
        fx.install_plugins(false);
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_us = fx.interns.intern_str("useState");
        let s_reg_raw = fx.interns.intern_str("rt_reg_raw");
        let s_reg_react = fx.interns.intern_str("register_component_react");
        let s_reg_react_ssr = fx.interns.intern_str("register_component_react_with_ssr");
        let s_hi = fx.interns.intern_str("hello");

        // 1. Exported root with mode = 5 (`#[component(export, render = "react")]`).
        let react_root_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(react_root_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 970);
            let hi = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
            let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi], JS_VAL, 971);
            let el = fx.emit_host_el(&mut b, e, "div", Some(hi_e));
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn("react_only_body", react_root_id, b.finish(), &[], false);
        }
        fx.add_exported_root_with_mode("ReactOnlyRoot", "react_only_body", react_root_id, 5);

        // 2. Wrapper chain: `register_component_react_with_ssr` -> `register_component_react` -> `rt_reg_raw(..., false)`.
        let reg_react_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                reg_react_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, REF_STR, REF_STR],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let f_p = b.param(JS_VAL, O);
            let n_p = b.param(REF_STR, O);
            let id_p = b.param(REF_STR, O);
            let f_bool = b.op(
                e,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
                BOOL,
                O,
            );
            let r = fx.emit_direct(
                &mut b,
                e,
                fx.reg_raw_id,
                s_reg_raw,
                vec![f_p, n_p, id_p, f_bool],
            );
            b.terminate(e, RTerm::Return(Some(r)));
            fx.add_fn(
                "register_component_react",
                reg_react_id,
                b.finish(),
                &["rt_reg_raw"],
                false,
            );
        }

        let reg_react_ssr_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                reg_react_ssr_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, JS_VAL, REF_STR, REF_STR],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let f_p = b.param(JS_VAL, O);
            let _ssr_p = b.param(JS_VAL, O);
            let n_p = b.param(REF_STR, O);
            let id_p = b.param(REF_STR, O);
            let r = fx.emit_direct(&mut b, e, reg_react_id, s_reg_react, vec![f_p, n_p, id_p]);
            b.terminate(e, RTerm::Return(Some(r)));
            fx.add_fn(
                "register_component_react_with_ssr",
                reg_react_ssr_id,
                b.finish(),
                &["register_component_react"],
                false,
            );
        }

        // 3. Internal `#[component(render = "react")]` child registered via `register_component_react_with_ssr`.
        let react_child_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(react_child_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 972);
            let el = fx.emit_host_el(&mut b, e, "span", None);
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn("react_child_body", react_child_id, b.finish(), &[], false);
        }

        let rc_cb_seed = fx.alloc_id();
        let rc_cb_ty = fx.alloc_closure_ty(rc_cb_seed);
        let rc_cb_id = fx.register_closure_item("react_child__cb", rc_cb_ty, rc_cb_seed.definition);
        {
            let mut b = FuncBuilder::new(rc_cb_id, js_sig(vec![rc_cb_ty, JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(rc_cb_ty, O);
            let raw = b.param(JS_VAL, O);
            let s_rc = fx.interns.intern_str("react_child_body");
            let r = fx.emit_direct(&mut b, e, react_child_id, s_rc, vec![raw]);
            b.terminate(e, RTerm::Return(Some(r)));
            fx.add_fn(
                "react_child__cb",
                rc_cb_id,
                b.finish(),
                &["react_child_body"],
                false,
            );
        }

        let rc_once_seed = fx.alloc_id();
        let rc_once_ty = fx.alloc_closure_ty(rc_once_seed);
        let rc_once_id =
            fx.register_closure_item("react_child__once", rc_once_ty, rc_once_seed.definition);
        {
            let mut b = FuncBuilder::new(rc_once_id, js_sig(vec![rc_once_ty]));
            let e = FuncBuilder::ENTRY;
            let _env = b.param(rc_once_ty, O);
            let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), rc_cb_ty, O);
            let js_fn = fx.emit_marker(&mut b, e, fx.s_callback1, vec![clos_v], JS_VAL, 973);
            let null_ssr = fx.emit_marker(&mut b, e, fx.s_null, vec![], JS_VAL, 974);
            let nm = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
            let reg = fx.emit_direct(
                &mut b,
                e,
                reg_react_ssr_id,
                s_reg_react_ssr,
                vec![js_fn, null_ssr, nm, nm],
            );
            b.terminate(e, RTerm::Return(Some(reg)));
            fx.add_fn(
                "react_child__once",
                rc_once_id,
                b.finish(),
                &["register_component_react_with_ssr", "react_child__cb"],
                false,
            );
        }

        // 4. Parent island rendering the `render = "react"` child inside >= 3 host elements -> HybridDom!
        let parent_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(parent_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let _raw = b.param(JS_VAL, O);
            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), rc_once_ty, O);
            let comp = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 975);
            let cel = fx.emit_comp_el(&mut b, e, comp);
            let h1 = fx.emit_host_el(&mut b, e, "section", Some(cel));
            let h2 = fx.emit_host_el(&mut b, e, "main", Some(h1));
            let h3 = fx.emit_host_el(&mut b, e, "div", Some(h2));
            b.terminate(e, RTerm::Return(Some(h3)));
            fx.add_fn(
                "hybrid_parent_body",
                parent_id,
                b.finish(),
                &["react_child__once"],
                false,
            );
        }
        fx.add_exported_root("HybridParent", "hybrid_parent_body", parent_id);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let _ = run(&mut fx.table, &mut fx.funcs, &fx.live, &fx.items, &facts);

        // Exported `ReactOnlyRoot` (mode 5) must be rewritten directly to `react_only_body`,
        // with zero `rt.us` rewrites and zero template rewrites.
        let export_fn = fx.funcs[&JsName::from("ReactOnlyRoot")].as_ref().unwrap();
        let export_interns = fx.table[&JsName::from("ReactOnlyRoot")]
            .jir
            .interns()
            .unwrap();
        let calls_direct_body = export_fn.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if export_interns.str(*link_name) == Some("react_only_body")
                )
            })
        });
        assert!(
            calls_direct_body,
            "mode 5 exported root must bypass dom_island_dispatch via direct body call"
        );
        let (orig_us, rt_us, guards) =
            count_hook_shapes(&fx.table, &fx.funcs, "react_only_body", "us");
        assert_eq!((orig_us, rt_us, guards), (1, 0, 0));
        assert_eq!(
            count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "react_only_body").0,
            0
        );
        assert_eq!(
            count_tpl_calls_and_objlits(&fx.table, &fx.funcs, "react_only_body").1,
            0
        );

        // Internal `react_child_body` (`_dom_eligible = false`) must NEVER be tagged `__mires_dom`
        // and its hooks must NEVER be rewritten to `rt.*`.
        let child_once_fn = fx.funcs[&JsName::from("react_child__once")]
            .as_ref()
            .unwrap();
        let child_once_interns = fx.table[&JsName::from("react_child__once")]
            .jir
            .interns()
            .unwrap();
        let tagged_dom = child_once_fn.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                call_host_intrinsic(op, child_once_interns) == Some(HostIntrinsic::PropSet)
            })
        });
        assert!(
            !tagged_dom,
            "render = \"react\" internal child must never be tagged __mires_dom = 1"
        );
        let (c_orig_us, c_rt_us, c_guards) =
            count_hook_shapes(&fx.table, &fx.funcs, "react_child_body", "us");
        assert_eq!((c_orig_us, c_rt_us, c_guards), (1, 0, 0));

        // Parent island rendering it must be classified as HybridDom (`rt_run_hybrid`) and retain
        // the portal plugin!
        let parent_export = fx.funcs[&JsName::from("HybridParent")].as_ref().unwrap();
        let parent_interns = fx.table[&JsName::from("HybridParent")]
            .jir
            .interns()
            .unwrap();
        let calls_hybrid = parent_export.blocks.iter().any(|blk| {
            blk.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        semantic: CallSemantic::Ordinary,
                        ..
                    } if parent_interns.str(*link_name) == Some("rt_run_hybrid")
                )
            })
        });
        assert!(
            calls_hybrid,
            "parent island wrapping render=\"react\" child must classify as HybridDom"
        );
        let (null_slots, _, _) = inspect_plugin_slots(&fx.table, &fx.funcs);
        assert!(
            !null_slots[PLUGIN_SLOT_PORTAL],
            "HybridDom parent wrapping render=\"react\" child must retain portal plugin"
        );
        assert!(
            null_slots[PLUGIN_SLOT_CHILD],
            "no Direct-DOM children exist so child plugin must be pruned"
        );
    }

    #[test]
    fn react_report_captures_renderers_reasons_and_plugins() {
        let mut fx = MiniFixture::new(false);
        fx.install_plugins(false);
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_us = fx.interns.intern_str("useState");
        let s_hi = fx.interns.intern_str("hello");

        let pure_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(pure_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 980);
            let hi = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
            let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi], JS_VAL, 981);
            let el = fx.emit_host_el(&mut b, e, "div", Some(hi_e));
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn("pure_body", pure_id, b.finish(), &[], false);
        }
        fx.add_exported_root("PureApp", "pure_body", pure_id);

        let forced_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(forced_id, js_sig(vec![JS_VAL]));
            let e = FuncBuilder::ENTRY;
            let raw = b.param(JS_VAL, O);
            let _st = MiniFixture::emit_extern(&mut b, e, b_us, s_us, vec![raw], 982);
            let hi = b.op(e, OpKind::Const(ConstTree::Str(s_hi)), REF_STR, O);
            let hi_e = fx.emit_marker(&mut b, e, fx.s_erase, vec![hi], JS_VAL, 983);
            let el = fx.emit_host_el(&mut b, e, "div", Some(hi_e));
            b.terminate(e, RTerm::Return(Some(el)));
            fx.add_fn("forced_body", forced_id, b.finish(), &[], false);
        }
        fx.add_exported_root_with_mode("ForcedApp", "forced_body", forced_id, 5);

        fx.sync_all_interns();
        let facts = analyze_program(&fx.table, &fx.funcs, &fx.live, &fx.items);
        let mut stats = super::super::ReactMemoPassStats::default();
        stats.memo_scopes_by_fn.insert(JsName::from("pure_body"), 2);
        stats.keyed_lists_by_fn.insert(JsName::from("pure_body"), 1);
        stats.callbacks_by_fn.insert(JsName::from("pure_body"), 3);
        let out = run_with_report(
            &mut fx.table,
            &mut fx.funcs,
            &fx.live,
            &fx.items,
            &facts,
            &stats,
        );
        let rep = out.report.expect("expected ReactArtifactReport");
        assert_eq!(rep.schema, REACT_REPORT_SCHEMA);
        assert_eq!(rep.components.len(), 2);
        let forced = rep
            .components
            .iter()
            .find(|c| c.name == "ForcedApp")
            .expect("ForcedApp component");
        assert_eq!(forced.role, ReactComponentRole::ExportedRoot);
        assert_eq!(forced.renderer, ReactRenderer::ReactVdom);
        assert_eq!(forced.reason, Some(ReactRendererReason::ForcedReactAttr));
        let pure = rep
            .components
            .iter()
            .find(|c| c.name == "PureApp")
            .expect("PureApp component");
        assert_eq!(pure.role, ReactComponentRole::ExportedRoot);
        assert_eq!(pure.renderer, ReactRenderer::DirectDom);
        assert_eq!(pure.reason, None);
        assert_eq!(pure.memo_scopes, 2);
        assert_eq!(pure.keyed_lists, 1);
        assert_eq!(pure.callbacks_stabilized, 3);
    }
}
