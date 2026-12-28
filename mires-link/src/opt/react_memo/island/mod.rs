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

#[cfg(test)]
#[path = "tests.rs"]
mod browser_only_tests;
mod classify;
mod discover;
mod eligibility;
mod ir_util;
mod plugins;
mod rewrite;
mod templates;

use std::collections::{BTreeMap, BTreeSet};

use mires_jsast::artifact::{
    ReactArtifactReport, ReactPlugin, ReactPluginUsage, ReactRendererReason,
};
use mires_object::jir::semantic::ItemId;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::repr::{PreAbi, RBlockId, ValueId, VerifiedFunc};
use crate::lower::js::host::ItemIndex;

use super::analysis::ProgramReactFacts;

pub(super) use discover::{
    discover_standalone_registered_components,
    discover_standalone_registered_components_with_callers,
};
pub(super) use eligibility::{component_display_name, compute_post_inline_live};
pub(super) use ir_util::is_object_is_call;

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

type FuncTable = BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>;
type OpSite = (JsName, RBlockId, usize);

/// Read-only bundle of whole-program linker tables used across island analysis passes.
#[derive(Clone, Copy)]
struct ProgramCtx<'a> {
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &'a FuncTable,
    items: &'a ItemIndex,
}

impl<'a> ProgramCtx<'a> {
    fn func_and_interns(&self, name: &JsName) -> Option<(&'a VerifiedFunc<PreAbi>, &'a Interns)> {
        let func = self.funcs.get(name)?.as_ref().ok()?;
        let interns = self.table.get(name)?.jir.interns()?;
        Some((func, interns))
    }
}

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

const fn all_runtime_plugins() -> ReactPluginUsage {
    ReactPluginUsage::all().without(ReactPlugin::Templates)
}

const fn fail_closed_dynamic_props(needs: &mut ReactPluginUsage) {
    needs.set(ReactPlugin::ExtraHooks);
    needs.set(ReactPlugin::Style);
    needs.set(ReactPlugin::BoolAttr);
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct IslandFactFlags(u16);

impl IslandFactFlags {
    const HAS_UNSUPPORTED_HOOK: u16 = 1 << 0;
    const CALLS_SUPPORTED_HOOK: u16 = 1 << 1;
    const READS_CONTEXT: u16 = 1 << 2;
    const PROVIDES_CONTEXT: u16 = 1 << 3;
    const CALLS_ERROR_OR_SUSPENSE: u16 = 1 << 4;
    const HAS_KEYED_LIST: u16 = 1 << 5;
    const HAS_FOREIGN_COMP: u16 = 1 << 6;
    const HAS_UNSAFE_FOREIGN: u16 = 1 << 7;
    const RETURNS_FOREIGN: u16 = 1 << 8;
    const WRITES_FOREIGN_TO_ARG0: u16 = 1 << 9;

    /// Flags propagated upward across call/SCC boundaries (`RETURNS_FOREIGN` and
    /// `WRITES_FOREIGN_TO_ARG0` are per-function properties).
    const PROPAGATED: u16 = Self::HAS_UNSUPPORTED_HOOK
        | Self::CALLS_SUPPORTED_HOOK
        | Self::READS_CONTEXT
        | Self::PROVIDES_CONTEXT
        | Self::CALLS_ERROR_OR_SUSPENSE
        | Self::HAS_KEYED_LIST
        | Self::HAS_FOREIGN_COMP
        | Self::HAS_UNSAFE_FOREIGN;

    #[inline]
    const fn has(self, flag: u16) -> bool {
        (self.0 & flag) != 0
    }

    #[inline]
    fn set(&mut self, flag: u16) {
        self.0 |= flag;
    }

    #[inline]
    fn merge_propagated(&mut self, other: Self) {
        self.0 |= other.0 & Self::PROPAGATED;
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct IslandFacts {
    flags: IslandFactFlags,
    host_el_count: u32,
}

impl IslandFacts {
    #[inline]
    const fn has(&self, flag: u16) -> bool {
        self.flags.has(flag)
    }

    #[inline]
    fn set(&mut self, flag: u16) {
        self.flags.set(flag);
    }

    #[inline]
    fn merge_propagated(&mut self, other: &Self) {
        self.flags.merge_propagated(other.flags);
    }
}

struct LocalFuncScan {
    base: IslandFacts,
    local_plugins: ReactPluginUsage,
    local_host_el_count: u32,
    elements: Vec<ElementSite>,
    direct_callees: Vec<JsName>,
    box_or_memo_closures: Vec<JsName>,
    internal_comp_sites: Vec<usize>,
    indirect_callees: Vec<JsName>,
}

/// Whole-program classification & reachability state produced before IR rewriting phases.
struct IslandPlan {
    runtime: IslandRuntime,
    reg_sites: Vec<RegisteredComponentSite>,
    root_sites: Vec<RootCallSite>,
    island_facts: BTreeMap<JsName, IslandFacts>,
    local_scans: BTreeMap<JsName, LocalFuncScan>,
    element_ctors: BTreeMap<JsName, ElementCtorSummary>,
    root_modes: BTreeMap<JsName, IslandMode>,
    root_reasons: BTreeMap<JsName, Option<ReactRendererReason>>,
    reachable_by_root: BTreeMap<JsName, BTreeSet<JsName>>,
    dom_child_indices: BTreeSet<usize>,
    active_live: BTreeSet<JsName>,
}

impl IslandPlan {
    fn downgrade_failed_hook_fns(&mut self, failed: &BTreeSet<JsName>) {
        for (root_body, reach) in &self.reachable_by_root {
            if reach.iter().any(|f| failed.contains(f)) {
                self.root_modes
                    .insert(root_body.clone(), IslandMode::VdomOnly);
                self.root_reasons.insert(
                    root_body.clone(),
                    Some(ReactRendererReason::HookRewriteRolledBack),
                );
            }
        }
        self.dom_child_indices = eligibility::classify_dom_children(
            &self.reg_sites,
            &self.root_modes,
            &self.reachable_by_root,
            &self.island_facts,
        );
    }

    fn hook_rewrite_targets(&self) -> BTreeSet<JsName> {
        eligibility::collect_hook_rewrite_targets(
            &self.root_sites,
            &self.root_modes,
            &self.local_scans,
            &self.reg_sites,
            &self.dom_child_indices,
            &self.runtime.runtime_fns,
        )
    }

    fn direct_hook_fns(
        &self,
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &FuncTable,
        items: &ItemIndex,
        facts: &ProgramReactFacts,
        hook_targets: &BTreeSet<JsName>,
    ) -> BTreeSet<JsName> {
        if !self.runtime.browser_dom_only {
            return BTreeSet::new();
        }
        let ctx = ProgramCtx {
            table,
            funcs,
            items,
        };
        eligibility::compute_direct_hook_fns(ctx, facts, self, hook_targets)
    }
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
    funcs: &mut FuncTable,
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

pub(super) fn run_with_report(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    pass_stats: &super::ReactMemoPassStats,
) -> IslandOutcome {
    let Some(mut plan) = build_island_plan(table, funcs, live, items, facts) else {
        return IslandOutcome {
            touched: BTreeSet::new(),
            report: None,
        };
    };

    let mut touched = BTreeSet::new();

    // 1. Rewrite hooks in functions reachable from PureDom / HybridDom roots BEFORE rewriting
    //    dispatch sites so any unexpected rollback fails closed by downgrading reaching roots.
    let final_direct_island_fns =
        run_hook_rewrites_phase(table, funcs, items, facts, &mut plan, &mut touched);

    // 2. Tag eligible internal Direct-DOM child components (`fn.__mires_dom = 1`).
    touched.extend(rewrite::tag_dom_children(
        table,
        funcs,
        &plan.reg_sites,
        &plan.dom_child_indices,
    ));

    // 3. Rewrite `dom_island_dispatch(raw_props, body_fn, 0|5)` root call sites.
    touched.extend(rewrite::rewrite_dispatch_sites(
        table,
        funcs,
        &plan.root_sites,
        &plan.root_modes,
        &plan.runtime,
    ));

    // 3B. Synthesize static DOM templates for PureDom island subgraphs.
    let (tpl_touched, tpl_specs, templates_by_fn) = if plan.runtime.plugins_site.is_some() {
        templates::synthesize_static_templates(table, funcs, &plan, &final_direct_island_fns)
    } else {
        (BTreeSet::new(), Vec::new(), BTreeMap::new())
    };
    touched.extend(tpl_touched);

    // 4. Slice unneeded optional Direct-DOM runtime plugins (and inject template specs) in
    //    `dom_island_plugins`.
    let mut final_plugins = ReactPluginUsage::default();
    if let Some(ref plugins_site) = plan.runtime.plugins_site {
        if let Some(mut needs) = plugins::compute_island_plugin_needs(funcs, &plan) {
            needs.templates = !tpl_specs.is_empty();
            final_plugins = needs;
            if plugins::slice_dom_island_plugins(table, funcs, plugins_site, needs, &tpl_specs) {
                touched.insert(plugins_site.fn_name.clone());
            }
        }
    }

    let report = eligibility::build_island_report(
        table,
        &plan,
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

fn build_island_plan(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &FuncTable,
    live: &BTreeSet<JsName>,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
) -> Option<IslandPlan> {
    let ctx = ProgramCtx {
        table,
        funcs,
        items,
    };
    let runtime = discover::discover_island_runtime(ctx, live, facts)?;
    let reg_helpers = discover::discover_reg_helpers(
        table,
        funcs,
        live,
        runtime.register_component_raw.as_ref(),
        &runtime.runtime_fns,
    );
    let reg_sites =
        discover::discover_registered_components(ctx, live, &runtime.runtime_fns, &reg_helpers);
    let root_sites = discover::discover_root_call_sites(ctx, live, &runtime);
    if root_sites.is_empty() {
        return None;
    }

    let (island_facts, local_scans, element_ctors) =
        classify::compute_island_facts(ctx, live, facts, &runtime, &reg_sites);
    let (root_modes, root_reasons) =
        eligibility::classify_roots_with_reasons(&root_sites, &island_facts);

    let all_root_bodies: BTreeSet<JsName> =
        root_sites.iter().map(|s| s.body_name.clone()).collect();
    let reachable_by_root = eligibility::compute_reachability_per_root(
        &all_root_bodies,
        &local_scans,
        &reg_sites,
        &runtime.runtime_fns,
    );
    let dom_child_indices = eligibility::classify_dom_children(
        &reg_sites,
        &root_modes,
        &reachable_by_root,
        &island_facts,
    );
    let active_live = compute_post_inline_live(table, funcs, live, items, facts);

    Some(IslandPlan {
        runtime,
        reg_sites,
        root_sites,
        island_facts,
        local_scans,
        element_ctors,
        root_modes,
        root_reasons,
        reachable_by_root,
        dom_child_indices,
        active_live,
    })
}

fn run_hook_rewrites_phase(
    table: &mut BTreeMap<JsName, LinkItem>,
    funcs: &mut FuncTable,
    items: &ItemIndex,
    facts: &ProgramReactFacts,
    plan: &mut IslandPlan,
    touched: &mut BTreeSet<JsName>,
) -> BTreeSet<JsName> {
    let hook_targets = plan.hook_rewrite_targets();
    let direct_hook_fns = plan.direct_hook_fns(table, funcs, items, facts, &hook_targets);

    let mut failed_hook_fns = BTreeSet::new();
    let mut staged_direct: Vec<(JsName, VerifiedFunc<PreAbi>, Interns)> = Vec::new();
    for fn_name in &hook_targets {
        if plan.runtime.runtime_fns.contains(fn_name) {
            continue;
        }
        if direct_hook_fns.contains(fn_name) {
            match rewrite::stage_hook_rewrite_in_func(table, funcs, fn_name, &plan.runtime, true) {
                rewrite::StagedHookRewrite::Unchanged => {}
                rewrite::StagedHookRewrite::Staged(staged) => {
                    let (updated, next_interns) = *staged;
                    staged_direct.push((fn_name.clone(), updated, next_interns));
                }
                rewrite::StagedHookRewrite::RolledBack => {
                    failed_hook_fns.insert(fn_name.clone());
                }
            }
        } else {
            match rewrite::rewrite_hooks_in_func(table, funcs, fn_name, &plan.runtime) {
                rewrite::HookRewriteResult::Unchanged => {}
                rewrite::HookRewriteResult::Committed => {
                    touched.insert(fn_name.clone());
                }
                rewrite::HookRewriteResult::RolledBack => {
                    failed_hook_fns.insert(fn_name.clone());
                }
            }
        }
    }

    if failed_hook_fns.is_empty() {
        for (fn_name, updated, next_interns) in staged_direct {
            rewrite::commit_hook_rewrite(
                table,
                funcs,
                &fn_name,
                &plan.runtime,
                updated,
                next_interns,
            );
            touched.insert(fn_name);
        }
        return direct_hook_fns;
    }

    debug_assert!(
        failed_hook_fns.is_empty(),
        "island hook rewrite rolled back on: {failed_hook_fns:?}"
    );
    plan.downgrade_failed_hook_fns(&failed_hook_fns);

    if !staged_direct.is_empty() {
        let surviving_targets = plan.hook_rewrite_targets();
        let surviving_direct = plan.direct_hook_fns(table, funcs, items, facts, &surviving_targets);
        let mut fallback_failed = BTreeSet::new();
        for (fn_name, updated, next_interns) in staged_direct {
            if surviving_direct.contains(&fn_name) {
                rewrite::commit_hook_rewrite(
                    table,
                    funcs,
                    &fn_name,
                    &plan.runtime,
                    updated,
                    next_interns,
                );
                touched.insert(fn_name);
            } else if surviving_targets.contains(&fn_name) {
                match rewrite::rewrite_hooks_in_func(table, funcs, &fn_name, &plan.runtime) {
                    rewrite::HookRewriteResult::Unchanged => {}
                    rewrite::HookRewriteResult::Committed => {
                        touched.insert(fn_name);
                    }
                    rewrite::HookRewriteResult::RolledBack => {
                        fallback_failed.insert(fn_name);
                    }
                }
            }
        }
        if !fallback_failed.is_empty() {
            plan.downgrade_failed_hook_fns(&fallback_failed);
        }
    }

    let final_targets = plan.hook_rewrite_targets();
    plan.direct_hook_fns(table, funcs, items, facts, &final_targets)
}
