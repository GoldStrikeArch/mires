//! Stage 7 commit preparation, AST verification, printing, and shared `CommitSink` driver.

use std::collections::{BTreeMap, BTreeSet};

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem};
use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::jsast;
use crate::lower::bstr::FatStrOptCtx;
#[cfg(test)]
use crate::lower::LoweredItem;
use crate::opt::pass_config::PassConfig;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::sourcemap::item_map;

use super::fat_region::InstalledStrRegion;
use super::phase_c::{absorb_const_into_fat_str_opt, LoweredBody, LoweredRow, PhaseCRow};

/// Formats a user-facing `file:line:col` location from `item`'s JIR [`OriginTable`], checking
/// the item's root span first and falling back to the first statement/origin source fact.
fn item_source_location(item: &LinkItem) -> Option<String> {
    let origins = item.jir.origins()?;
    let interns = item.jir.interns()?;
    let fact_id = origins
        .root
        .or_else(|| origins.origins.iter().find_map(|origin| origin.source))?;
    let fact = interns.source_fact(fact_id)?;
    let file = interns.str(fact.file)?;
    if file.is_empty() {
        return None;
    }
    Some(format!("{file}:{}:{}", fact.line, fact.col + 1))
}

/// Walks `table` iteratively (BFS from exported roots) to find a shortest caller chain reaching
/// `target`, returning displayable paths ordered from immediate caller back to the root.
fn reachability_chain_from_table(
    table: &BTreeMap<JsName, LinkItem>,
    target: &JsName,
) -> Vec<String> {
    let mut parents: BTreeMap<&JsName, &JsName> = BTreeMap::new();
    let mut visited: BTreeSet<&JsName> = BTreeSet::new();
    let mut queue: std::collections::VecDeque<&JsName> = std::collections::VecDeque::new();

    for (name, item) in table {
        if item.linkage.is_root() && visited.insert(name) {
            queue.push_back(name);
        }
    }

    let mut found = visited.contains(target);
    while !found {
        let Some(current) = queue.pop_front() else {
            break;
        };
        let Some(item) = table.get(current) else {
            continue;
        };
        for dep in &item.refs {
            let Some((dep_key, _)) = table.get_key_value(dep) else {
                continue;
            };
            if visited.insert(dep_key) {
                parents.insert(dep_key, current);
                if dep_key == target {
                    found = true;
                    break;
                }
                queue.push_back(dep_key);
            }
        }
    }

    if !found {
        return Vec::new();
    }
    let mut chain = Vec::new();
    let mut cursor = target;
    while let Some(&caller) = parents.get(cursor) {
        let label = table
            .get(caller)
            .filter(|item| !item.debug_path.is_empty())
            .map(|item| item.debug_path.clone())
            .unwrap_or_else(|| caller.as_str().to_owned());
        chain.push(label);
        cursor = caller;
    }
    chain
}

pub(super) fn emit_lowering_declined_diag(
    dcx: &Sink,
    name: &JsName,
    decline: Option<&Decline>,
    item: Option<&LinkItem>,
    table: Option<&BTreeMap<JsName, LinkItem>>,
) {
    let debug_path = item
        .map(|it| it.debug_path.as_str())
        .filter(|path| !path.is_empty());
    let display_name = debug_path.unwrap_or_else(|| name.as_str());
    let headline = match decline {
        Some(reason) => format!("mires: cannot lower `{display_name}` to JavaScript: {reason}"),
        None => format!("mires: cannot lower `{display_name}` to JavaScript"),
    };
    let mut diag = dcx.struct_err(headline);
    if let Some(loc) = item.and_then(item_source_location) {
        diag.note(format!("at {loc}"));
    }
    if let Some(path) = debug_path {
        if path != name.as_str() {
            diag.note(format!("symbol `{}`", name.as_str()));
        }
    }
    if let Some(table) = table {
        for caller in reachability_chain_from_table(table, name) {
            diag.note(format!("required by `{caller}`"));
        }
    }
    diag.emit();
}

/// Purely formatted output of [`prepare_apply`], ready to install into a [`LinkItem`].
pub(super) struct PreparedApply {
    pub(super) js: String,
    pub(super) refs: BTreeSet<JsName>,
    pub(super) map: ItemMap,
    pub(super) dts: Option<crate::dts::Dts>,
    pub(super) zombies: Vec<crate::item::Zombie>,
    pub(super) applied: Applied,
}

impl PreparedApply {
    pub(super) fn install(self, item: &mut LinkItem) -> Applied {
        // Subsequent reachability walks must follow the emitted body.
        item.js = self.js;
        item.refs = self.refs;
        item.map = self.map;
        // Preserve the encoded signature when lowering supplies no override.
        if self.dts.is_some() {
            item.dts = self.dts;
        }
        item.zombies = self.zombies;
        self.applied
    }
}

pub(super) enum CommitAction {
    Missing,
    Declined(Decline),
    Applied(Box<PreparedApply>),
    Refused { message: String, decline: Decline },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DeclineSource {
    LowerDeclined,
    ApplyRefused,
}

impl DeclineSource {
    #[inline]
    pub(super) const fn refs_equal(self) -> bool {
        matches!(self, Self::LowerDeclined)
    }
}

pub(super) struct CommitItemMeta<E> {
    pub(super) name: JsName,
    pub(super) class: crate::jir::summary::ItemClass,
    pub(super) stats: OptStats,
    pub(super) alloc: Option<String>,
    pub(super) js_alloc_json: Option<String>,
    pub(super) extra: E,
}

/// Lane-specific outcome & cache bookkeeping plugged into the shared Stage 7 commit driver.
pub(super) trait CommitSink {
    type Extra;

    fn observe_stats(&mut self, _stats: &OptStats) {}

    fn on_applied(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        ready: Box<PreparedApply>,
        item: &mut LinkItem,
    );

    fn on_declined(
        &mut self,
        meta: CommitItemMeta<Self::Extra>,
        decline: Decline,
        source: DeclineSource,
    );
}

/// Shared Stage 7 commit driver across monolithic, ThinLTO, and baseline lanes.
///
/// Installs every `Applied` declaration into `table`, reports refusal errors to `dcx`, routes
/// lane-specific outcome/cache bookkeeping through `sink`, and emits deterministic
/// `emit_lowering_declined_diag` diagnostics after installation.
pub(super) fn commit_prepared_items<S: CommitSink>(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    items: impl IntoIterator<Item = (PreparedCommit, S::Extra)>,
    sink: &mut S,
) {
    commit_prepared_items_with_post_o_filter(dcx, table, items, sink, None, |_| false);
}

/// Like [`commit_prepared_items`], but when a declined item was excluded from post-Phase-O
/// whole-program layout analysis (`is_unaudited_post_o(name)` — e.g. a function inlined away in
/// Phase O or an intercepted hook fallback body), verifies post-lowering JS reachability from
/// `opts.roots()` over the installed `table`:
/// - if the item is provably unreachable in the final lowered JS call graph, suppresses the hard
///   link error (it will never be emitted);
/// - if the item IS reachable (or no root seeds exist), fails closed and emits the hard link error.
pub(super) fn commit_prepared_items_with_post_o_filter<S: CommitSink>(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    items: impl IntoIterator<Item = (PreparedCommit, S::Extra)>,
    sink: &mut S,
    opts: Option<&Opts>,
    is_unaudited_post_o: impl Fn(&JsName) -> bool,
) {
    struct TableRefPolicy<'a>(&'a BTreeMap<JsName, LinkItem>);
    impl crate::analysis::reach::ReachPolicy<JsName> for TableRefPolicy<'_> {
        fn expand(&mut self, node: &JsName, enqueue: &mut dyn FnMut(JsName)) {
            if let Some(item) = self.0.get(node) {
                for r in &item.refs {
                    if self.0.contains_key(r) {
                        enqueue(r.clone());
                    }
                }
            }
        }
    }

    let mut declined_diags: BTreeMap<JsName, Decline> = BTreeMap::new();
    for (prepared, extra) in items {
        sink.observe_stats(&prepared.stats);
        let Some(item) = table.get_mut(&prepared.name) else {
            continue;
        };
        let class = item.jir.summary().map(|s| s.class()).unwrap_or_default();
        let meta = CommitItemMeta {
            name: prepared.name,
            class,
            stats: prepared.stats,
            alloc: prepared.alloc,
            js_alloc_json: prepared.js_alloc_json,
            extra,
        };
        match prepared.action {
            CommitAction::Missing => continue,
            CommitAction::Applied(ready) => {
                sink.on_applied(meta, ready, item);
            }
            CommitAction::Declined(decline) => {
                declined_diags.insert(meta.name.clone(), decline.clone());
                sink.on_declined(meta, decline, DeclineSource::LowerDeclined);
            }
            CommitAction::Refused { message, decline } => {
                dcx.err(message);
                declined_diags.insert(meta.name.clone(), decline.clone());
                sink.on_declined(meta, decline, DeclineSource::ApplyRefused);
            }
        }
    }
    if declined_diags.is_empty() {
        return;
    }
    let final_live: Option<BTreeSet<JsName>> = opts.and_then(|o| {
        if !declined_diags.keys().any(&is_unaudited_post_o) {
            return None;
        }
        let seeds = crate::analysis::reach::root_seeds(table, o.roots(), true);
        if seeds.is_empty() {
            return None;
        }
        Some(crate::analysis::reach::walk_reachable(
            seeds,
            &mut TableRefPolicy(table),
        ))
    });
    // JIR is the only lowering lane: any reachable (or audited) item that fails to lower is a
    // hard link error. Only proven-unreachable post-Phase-O dead items may be skipped.
    for (name, decline) in &declined_diags {
        if is_unaudited_post_o(name) && final_live.as_ref().is_some_and(|live| !live.contains(name))
        {
            continue;
        }
        emit_lowering_declined_diag(dcx, name, Some(decline), table.get(name), Some(&*table));
    }
}

pub(crate) struct PreparedCommit {
    pub(super) name: JsName,
    pub(super) stats: OptStats,
    pub(super) alloc: Option<String>,
    pub(super) js_alloc_json: Option<String>,
    pub(super) action: CommitAction,
}

/// Fast O(prefix) pre-filter matching `post_opt::coalesce::CoalescePolicy::min_prefix_uninit`:
/// returns `true` iff `decl` is a `FunctionDecl` whose leading `let`/`const` prefix declares at
/// least `policy.min_prefix_uninit()` uninitialized `let` locals.
pub(super) fn has_coalesce_uninit_threshold(
    decl: &jsast::Stmt,
    policy: crate::lower::js::post_opt::CoalescePolicy,
) -> bool {
    let threshold = policy.min_prefix_uninit();
    let jsast::Stmt::FunctionDecl { body, .. } = decl else {
        return false;
    };
    let mut uninit = 0usize;
    for stmt in body {
        match stmt {
            jsast::Stmt::Let(_, init) => {
                if init.is_none() {
                    uninit += 1;
                    if uninit >= threshold {
                        return true;
                    }
                }
            }
            jsast::Stmt::Lets(decls) => {
                for (_, init) in decls {
                    if init.is_none() {
                        uninit += 1;
                        if uninit >= threshold {
                            return true;
                        }
                    }
                }
            }
            jsast::Stmt::Const(_, _) => {}
            _ => break,
        }
    }
    false
}

fn stmt_shallow_weight(stmt: &jsast::Stmt) -> usize {
    match stmt {
        jsast::Stmt::Lets(decls) => decls.len().max(1),
        jsast::Stmt::Switch(_, cases) => {
            cases.iter().map(|c| c.body().len() + 1).sum::<usize>() + 1
        }
        jsast::Stmt::LoopForever(body) | jsast::Stmt::While(_, body) => {
            body.iter().map(stmt_shallow_weight).sum::<usize>() + 1
        }
        jsast::Stmt::If(_, then_b, else_b) => {
            1 + then_b.len() + else_b.as_ref().map_or(0, Vec::len)
        }
        jsast::Stmt::TryCatch { body, handler, .. } => 1 + body.len() + handler.len(),
        jsast::Stmt::Labeled(_, inner) => stmt_shallow_weight(inner) + 1,
        _ => 1,
    }
}

pub(super) fn decl_work_weight(item: &LoweredBody) -> usize {
    let body_weight = match item.decl.as_stmt() {
        jsast::Stmt::FunctionDecl { body, .. } => body.iter().map(stmt_shallow_weight).sum(),
        _ => 1,
    };
    body_weight + item.names.len() + item.refs.len()
}

pub(super) fn sort_lowered_by_work_weight(lowered: Vec<LoweredRow>) -> Vec<(usize, LoweredRow)> {
    let total = lowered.len();
    let weights: Vec<usize> = if total > 256 && crate::par::num_threads() > 1 {
        crate::par::map(&lowered, |row| {
            row.result.as_ref().ok().map_or(0, decl_work_weight)
        })
    } else {
        lowered
            .iter()
            .map(|row| row.result.as_ref().ok().map_or(0, decl_work_weight))
            .collect()
    };
    let mut order: Vec<(usize, usize)> = weights
        .into_iter()
        .enumerate()
        .map(|(idx, weight)| (weight, idx))
        .collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut slots: Vec<Option<LoweredRow>> = lowered.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|(_, idx)| {
            let row = slots[idx]
                .take()
                .expect("invariant: unique index per lowered item");
            (idx, row)
        })
        .collect()
}

/// Shared read-only lane tables and plans passed to Stage 7 commit preparation.
pub(super) struct PrepareCommitsCx<'a> {
    pub(super) table: &'a BTreeMap<JsName, LinkItem>,
    pub(super) defined: &'a BTreeSet<JsName>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) opts: &'a Opts,
    pub(super) plain_box_only: bool,
    pub(super) str_region: &'a InstalledStrRegion,
    pub(super) plan: &'a AbiPlan,
    pub(super) fat_str_opt_base: &'a FatStrOptCtx,
}

/// Runs the pure per-item rewrite, local coalescing, local shortening, and JS printing passes in
/// parallel while preserving the exact input order for diagnostic reporting and table installation.
pub(super) fn prepare_commits(
    cx: &PrepareCommitsCx<'_>,
    lowered: Vec<LoweredRow>,
) -> Vec<PreparedCommit> {
    let PrepareCommitsCx {
        table,
        defined,
        live,
        opts,
        plain_box_only,
        str_region,
        plan,
        fat_str_opt_base,
    } = *cx;
    if lowered.is_empty() {
        return Vec::new();
    }
    let pass_cfg = PassConfig::from_opts(opts);
    let needs_telemetry = opts.needs_lane_telemetry();
    let run_bstr_opt = pass_cfg.bstr_opt();
    let run_post_opt = pass_cfg.post_opt();
    let mut fat_str_opt = fat_str_opt_base.clone();
    if run_bstr_opt && str_region.has_fat_items() && opts.is_optimized() {
        for row in &lowered {
            if let Ok(item) = &row.result {
                absorb_const_into_fat_str_opt(item.decl.as_stmt(), &mut fat_str_opt);
            }
        }
    }
    let is_size_mode = opts.profile() == Some(crate::opts::Profile::ReleaseSize);
    let needs_speed_coalesce = !is_size_mode
        && run_post_opt
        && opts.is_optimized()
        && lowered.iter().any(|row| {
            row.result.as_ref().is_ok_and(|item| {
                has_coalesce_uninit_threshold(
                    item.decl.as_stmt(),
                    crate::lower::js::post_opt::CoalescePolicy::Speed { is_recursive: true },
                )
            })
        });
    let recursive_fns = needs_speed_coalesce.then(|| {
        if crate::par::num_threads() <= 1 {
            crate::lower::js::post_opt::recursive_function_names(
                lowered
                    .iter()
                    .filter_map(|row| row.result.as_ref().ok().map(|item| item.decl.as_stmt())),
            )
        } else {
            let decls: Vec<&jsast::Stmt> = lowered
                .iter()
                .filter_map(|row| row.result.as_ref().ok().map(|item| item.decl.as_stmt()))
                .collect();
            crate::lower::js::post_opt::recursive_function_names_par(&decls)
        }
    });
    let verify_cfg = crate::opt::witness::enabled().then(|| {
        let mut known_globals: BTreeSet<&str> = defined.iter().map(JsName::as_str).collect();
        for spill in plan.spill_names() {
            known_globals.insert(spill.as_str());
        }
        let sentinel_err = plan.sentinel_err_name().map(JsName::as_str);
        if let Some(se) = sentinel_err {
            known_globals.insert(se);
        }
        crate::lower::js::verify_ast::VerifyConfig {
            spills: plan.spill_names(),
            spills_exact: true,
            sentinel_err,
            known_globals,
        }
    });
    let apply_ctx = ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt: &fat_str_opt,
        plain_box_only,
        verify_cfg: verify_cfg.as_ref(),
    };
    let total = lowered.len();
    let work = sort_lowered_by_work_weight(lowered);
    let prepared = crate::par::map_owned(work, |(idx, row)| {
        let LoweredRow {
            name,
            result: lowering_res,
            stats,
            alloc,
        } = row;
        let js_alloc_json = if needs_telemetry {
            lowering_res.as_ref().ok().map(|lowered_body| {
                crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                    lowered_body.decl.as_stmt(),
                    &lowered_body.js_alloc_origins,
                )
                .to_json()
            })
        } else {
            None
        };
        let is_recursive = recursive_fns
            .as_ref()
            .is_some_and(|set| set.contains(name.as_str()));
        let item_fat = str_region.is_fat(&name, Some(plan));
        let action = match table.get(&name) {
            None => CommitAction::Missing,
            Some(item) => match lowering_res {
                Err(decline) => CommitAction::Declined(decline),
                Ok(lowered_body) => match prepare_apply(
                    item,
                    lowered_body,
                    &apply_ctx,
                    ApplyFlags {
                        fat_str: item_fat,
                        is_recursive,
                    },
                ) {
                    Ok(ready) => CommitAction::Applied(Box::new(ready)),
                    Err((message, decline)) => CommitAction::Refused { message, decline },
                },
            },
        };
        (
            idx,
            PreparedCommit {
                name,
                stats,
                alloc,
                js_alloc_json,
                action,
            },
        )
    });
    let mut ordered: Vec<Option<PreparedCommit>> = (0..total).map(|_| None).collect();
    for (idx, commit) in prepared {
        ordered[idx] = Some(commit);
    }
    ordered
        .into_iter()
        .map(|slot| slot.expect("every commit item prepared"))
        .collect()
}

/// Sparse Stage 7 commit preparation: reuses pre-rendered [`PreparedCommit`]s for all `Streamed`
/// rows and runs `prepare_apply` in parallel ONLY on `Retained` rows.
pub(super) fn prepare_commits_sparse(
    cx: &PrepareCommitsCx<'_>,
    rows: Vec<PhaseCRow>,
    recursive_fns: Option<&BTreeSet<JsName>>,
) -> Vec<PreparedCommit> {
    let PrepareCommitsCx {
        table,
        defined,
        live,
        opts,
        plain_box_only,
        str_region,
        plan,
        fat_str_opt_base,
    } = *cx;

    let total = rows.len();
    if total == 0 {
        return Vec::new();
    }
    let needs_telemetry = opts.needs_lane_telemetry();
    let run_bstr_opt = PassConfig::from_opts(opts).bstr_opt();
    let mut fat_str_opt = fat_str_opt_base.clone();

    let mut ordered: Vec<Option<PreparedCommit>> = (0..total).map(|_| None).collect();
    let mut retained_work: Vec<(usize, LoweredRow)> = Vec::new();

    for (idx, row) in rows.into_iter().enumerate() {
        match row {
            PhaseCRow::Streamed { commit, .. } => {
                ordered[idx] = Some(commit);
            }
            PhaseCRow::Declined {
                name,
                decline,
                stats,
                alloc,
            } => {
                let action = if table.contains_key(&name) {
                    CommitAction::Declined(decline)
                } else {
                    CommitAction::Missing
                };
                ordered[idx] = Some(PreparedCommit {
                    name,
                    stats,
                    alloc,
                    js_alloc_json: None,
                    action,
                });
            }
            PhaseCRow::Retained(entry) => {
                let row = *entry;
                if let Ok(body) = &row.result {
                    if run_bstr_opt && str_region.has_fat_items() && opts.is_optimized() {
                        absorb_const_into_fat_str_opt(body.decl.as_stmt(), &mut fat_str_opt);
                    }
                }
                retained_work.push((idx, row));
            }
        }
    }

    if !retained_work.is_empty() {
        let verify_cfg = crate::opt::witness::enabled().then(|| {
            let mut known_globals: BTreeSet<&str> = defined.iter().map(JsName::as_str).collect();
            for spill in plan.spill_names() {
                known_globals.insert(spill.as_str());
            }
            let sentinel_err = plan.sentinel_err_name().map(JsName::as_str);
            if let Some(se) = sentinel_err {
                known_globals.insert(se);
            }
            crate::lower::js::verify_ast::VerifyConfig {
                spills: plan.spill_names(),
                spills_exact: true,
                sentinel_err,
                known_globals,
            }
        });
        let apply_ctx = ApplyCtx {
            defined,
            live,
            opts,
            fat_str_opt: &fat_str_opt,
            plain_box_only,
            verify_cfg: verify_cfg.as_ref(),
        };
        retained_work.sort_by(|(a_idx, a), (b_idx, b)| {
            let weight = |row: &LoweredRow| row.result.as_ref().ok().map_or(0, decl_work_weight);
            weight(b).cmp(&weight(a)).then_with(|| a_idx.cmp(b_idx))
        });
        let prepared = crate::par::map_owned(retained_work, |(idx, row)| {
            let LoweredRow {
                name,
                result: lowering_res,
                stats,
                alloc,
            } = row;
            let js_alloc_json = if needs_telemetry {
                lowering_res.as_ref().ok().map(|lowered_body| {
                    crate::analysis::js_alloc::JsAllocSites::of_with_origins(
                        lowered_body.decl.as_stmt(),
                        &lowered_body.js_alloc_origins,
                    )
                    .to_json()
                })
            } else {
                None
            };
            let is_recursive = recursive_fns.is_some_and(|set| set.contains(&name));
            let item_fat = str_region.is_fat(&name, Some(plan));
            let action = match table.get(&name) {
                None => CommitAction::Missing,
                Some(item) => match lowering_res {
                    Err(decline) => CommitAction::Declined(decline),
                    Ok(lowered_body) => match prepare_apply(
                        item,
                        lowered_body,
                        &apply_ctx,
                        ApplyFlags {
                            fat_str: item_fat,
                            is_recursive,
                        },
                    ) {
                        Ok(ready) => CommitAction::Applied(Box::new(ready)),
                        Err((message, decline)) => CommitAction::Refused { message, decline },
                    },
                },
            };
            (
                idx,
                PreparedCommit {
                    name,
                    stats,
                    alloc,
                    js_alloc_json,
                    action,
                },
            )
        });
        for (idx, commit) in prepared {
            ordered[idx] = Some(commit);
        }
    }

    ordered
        .into_iter()
        .map(|slot| slot.expect("every sparse commit item prepared"))
        .collect()
}

pub(super) struct ApplyCtx<'a> {
    pub(super) defined: &'a BTreeSet<JsName>,
    pub(super) live: &'a BTreeSet<JsName>,
    pub(super) opts: &'a Opts,
    pub(super) fat_str_opt: &'a FatStrOptCtx,
    pub(super) plain_box_only: bool,
    pub(super) verify_cfg: Option<&'a crate::lower::js::verify_ast::VerifyConfig<'a>>,
}

#[derive(Clone, Copy)]
pub(super) struct ApplyFlags {
    pub(super) fat_str: bool,
    pub(super) is_recursive: bool,
}

/// Validates, post-rewrites, coalesces locals, shortens locals, and prints one lowering without
/// mutating `item` or touching the diagnostics sink.
pub(super) fn prepare_apply(
    item: &LinkItem,
    mut lowered: LoweredBody,
    ctx: &ApplyCtx<'_>,
    flags: ApplyFlags,
) -> Result<PreparedApply, (String, Decline)> {
    let ApplyFlags {
        fat_str,
        is_recursive,
    } = flags;
    let ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt,
        plain_box_only,
        verify_cfg,
    } = *ctx;
    // Validate that the lowerer's declared `refs` match its emitted declaration BEFORE `bstr::rewrite`
    // rewrites `__rt.*` calls and updates `lowered.refs` accordingly. Gated to debug/test/witness
    // builds because every lowering and `hoist_consts` maintains `lowered.refs` directly, while
    // `rewrote_decl`, `coalesced`, and `refusal` still verify live/defined refs unconditionally.
    if cfg!(any(debug_assertions, test)) || crate::opt::witness::enabled() {
        let pre_rewrite_refs = refs_of(lowered.decl.as_stmt(), &item.name);
        if lowered.refs != pre_rewrite_refs {
            let message = format!(
                "internal error: `{}` lowered with inconsistent refs (declared {:?}, actual {:?})",
                item.name, lowered.refs, pre_rewrite_refs
            );
            return Err((
                message,
                refs_disagreement("lowered refs disagree with declaration"),
            ));
        }
    }
    let pass_cfg = PassConfig::from_opts(opts);
    let run_bstr_opt =
        pass_cfg.bstr_opt() && crate::opt::bisect::enabled("bstr_opt", item.name.as_str());
    let run_post_opt =
        pass_cfg.post_opt() && crate::opt::bisect::enabled("post_opt", item.name.as_str());
    let has_rt = lowered.refs.contains(crate::link::SHIM_NAMESPACE);
    let mut rewrote_decl = false;
    if !fat_str {
        if has_rt && run_bstr_opt {
            rewrote_decl |= lowered
                .decl
                .edit_if_changed(|stmt| crate::lower::bstr::rewrite(stmt, opts));
        }
    } else if run_bstr_opt && fat_str && opts.is_optimized() {
        rewrote_decl |= lowered
            .decl
            .edit_if_changed(|stmt| crate::lower::bstr::rewrite_fat_str_decl(stmt, fat_str_opt));
    }
    if run_bstr_opt && opts.is_optimized() && plain_box_only && (has_rt || rewrote_decl) {
        rewrote_decl |= lowered
            .decl
            .edit_if_changed(crate::lower::bstr::rewrite_plain_boxes);
    }
    if rewrote_decl {
        lowered.refs = refs_of(lowered.decl.as_stmt(), &item.name);
    }
    let coalesce_policy = if opts.profile() == Some(crate::opts::Profile::ReleaseSize) {
        crate::lower::js::post_opt::CoalescePolicy::Size
    } else {
        crate::lower::js::post_opt::CoalescePolicy::Speed { is_recursive }
    };
    let coalesced = run_post_opt
        && opts.is_optimized()
        && has_coalesce_uninit_threshold(lowered.decl.as_stmt(), coalesce_policy)
        && lowered.decl.edit_if_changed(|stmt| {
            crate::lower::js::post_opt::coalesce_disjoint_locals_decl(stmt, coalesce_policy)
        });
    // `Decl` auto-demotes on any edit above, so `ensure_verified` checks iff unverified.
    if let Some(cfg) = verify_cfg {
        lowered
            .decl
            .ensure_verified(&item.name, "post-link passes", cfg)?;
    }
    // Coalescing may have changed the declaration since the last reference scan.
    let post_coalesce_refs = coalesced.then(|| refs_of(lowered.decl.as_stmt(), &item.name));
    let refs_ref = post_coalesce_refs.as_ref().unwrap_or(&lowered.refs);
    let refs_changed = match refusal(item, &lowered, refs_ref, defined, live) {
        Ok(changed) => changed,
        Err((message, what)) => {
            return Err((message, refs_disagreement(what)));
        }
    };
    let refs = post_coalesce_refs.unwrap_or(lowered.refs);
    let mut names = lowered.names;
    if opts.minify().is_enabled() {
        crate::minify::shorten_locals_decl(lowered.decl.edit_mut(), &mut names, opts.minify());
        if let Some(cfg) = verify_cfg {
            lowered
                .decl
                .ensure_verified(&item.name, "local minification", cfg)?;
        }
    }
    let decl = lowered.decl.into_stmt();
    // What the item costs minified, measured only when lane telemetry is requested so ordinary
    // links skip cloning, local-shortening, and compact-printing every item a second time.
    let bytes_min = if opts.needs_lane_telemetry() {
        measure_bytes_min(&decl, opts)
    } else {
        0
    };
    let (js, map) = if opts.source_map() {
        let (js, mappings) = jsast::render_item_mapped(
            &decl,
            item.kind,
            &item.debug_path,
            lowered.loc,
            &names,
            opts.comments(),
            opts,
        );
        (js, item_map(mappings))
    } else {
        let print_opts = jsast::PrintOptions::from_opts(opts);
        let js = if opts.comments() && item.kind != ItemKind::Const {
            let header = jsast::comment(item.debug_path.clone());
            jsast::program_to_string_with_options(&[header, decl], print_opts)
        } else {
            jsast::program_to_string_with_options(std::slice::from_ref(&decl), print_opts)
        };
        (js, ItemMap::default())
    };
    let bytes = js.len();
    Ok(PreparedApply {
        js,
        refs,
        map,
        dts: lowered.dts,
        zombies: lowered.zombies,
        applied: Applied {
            bytes,
            bytes_min,
            refs_changed,
        },
    })
}

fn measure_bytes_min(decl: &jsast::Stmt, opts: &Opts) -> usize {
    let target = opts.ecma_target();
    if opts.minify().is_enabled() {
        return jsast::decl_compact_len(decl, target);
    }
    if let Some(delta) = crate::minify::shorten_locals_len_delta(decl, target) {
        let base = jsast::decl_compact_len(decl, target) as isize;
        return usize::try_from(base + delta)
            .expect("shortened compact byte length stays nonnegative");
    }
    let mut measured = decl.clone();
    crate::minify::shorten_locals_for_measurement(&mut measured);
    jsast::decl_compact_len(&measured, target)
}

#[cfg(test)]
pub(super) fn apply(
    dcx: &Sink,
    item: &mut LinkItem,
    lowered: LoweredItem,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
    fat_str: bool,
) -> Result<Applied, Decline> {
    let empty_fat_opt = FatStrOptCtx::default();
    let verify_cfg =
        crate::opt::witness::enabled().then(|| crate::lower::js::verify_ast::VerifyConfig {
            spills: &[],
            spills_exact: true,
            sentinel_err: None,
            known_globals: defined.iter().map(JsName::as_str).collect(),
        });
    let ctx = ApplyCtx {
        defined,
        live,
        opts,
        fat_str_opt: &empty_fat_opt,
        plain_box_only: false,
        verify_cfg: verify_cfg.as_ref(),
    };
    match prepare_apply(
        item,
        LoweredBody::from_item(lowered, false),
        &ctx,
        ApplyFlags {
            fat_str,
            is_recursive: false,
        },
    ) {
        Ok(prepared) => Ok(prepared.install(item)),
        Err((message, decline)) => {
            dcx.err(message);
            Err(decline)
        }
    }
}

/// What installing one lowering cost, and whether it moved the program's reachability.
pub(super) struct Applied {
    /// The bytes the lowering printed.
    pub(super) bytes: usize,
    /// The bytes it takes printed compact.
    pub(super) bytes_min: usize,
    /// Whether the installed references require another reachability walk.
    pub(super) refs_changed: bool,
}

/// Check dependencies before mutating the table so a shared plan can still be retried.
pub(super) fn refusal(
    item: &LinkItem,
    lowered: &LoweredBody,
    refs: &BTreeSet<JsName>,
    defined: &BTreeSet<JsName>,
    live: &BTreeSet<JsName>,
) -> Result<bool, (String, &'static str)> {
    if !std::ptr::eq(refs, &lowered.refs) && refs != &lowered.refs {
        return Err((
            format!(
                "mires: the JIR lowering of `{}` declared references its declaration \
                 does not make; this is a compiler bug, please report it",
                item.name.as_str()
            ),
            "the lowering's declared refs",
        ));
    }
    let lowered_links = linkable(refs, defined);
    let baseline_links = linkable(&item.refs, defined);
    let unprepared: Vec<&&JsName> = lowered_links
        .iter()
        .filter(|name| !live.contains(**name) && !baseline_links.contains(*name))
        .collect();
    if !unprepared.is_empty() {
        return Err((
            format!(
                "mires: the JIR lowering of `{}` references {unprepared:?}, which the \
                 link step did not prepare: not reachable, and not referenced by the baseline \
                 either. This is a compiler bug, please report it",
                item.name.as_str(),
            ),
            "what the link step prepared",
        ));
    }
    Ok(lowered_links != baseline_links)
}

fn refs_disagreement(what: &str) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op: OpClass::Other,
        detail: format!("the JIR lowering disagrees with {what}"),
    })
}

/// The subset of `refs` that has any effect on the program.
///
/// `refs` contains free identifier uses. Reachability follows names the item table defines;
/// `stub_missing` supplies a throwing body for an undefined namer-shaped `$h` name. Other free
/// names, such as JavaScript builtins, do not create dependencies between linked items.
fn linkable<'a>(refs: &'a BTreeSet<JsName>, defined: &BTreeSet<JsName>) -> BTreeSet<&'a JsName> {
    refs.iter()
        .filter(|name| defined.contains(*name) || crate::link::is_namer_name(name.as_str()))
        .collect()
}

/// Only free uses other than the declaration's own name can add dependencies.
pub(crate) fn refs_of(decl: &jsast::Stmt, name: &JsName) -> BTreeSet<JsName> {
    let mut refs = BTreeSet::new();
    jsast::visit_free_idents(decl, &mut |ident| {
        if ident != name.as_str() && !refs.contains(ident) {
            refs.insert(JsName::new(ident.to_owned()));
        }
    });
    refs
}

/// Returns `true` if `expr` contains an `Expr::BigInt` literal anywhere inside its pure
/// container/subexpression tree (used to guard ES2018 module-level hoisted const initializers).
pub(super) fn expr_contains_bigint(expr: &jsast::Expr) -> bool {
    match expr {
        jsast::Expr::BigInt(_) => true,
        jsast::Expr::Unary(_, inner) | jsast::Expr::Member(inner, _) => expr_contains_bigint(inner),
        jsast::Expr::Binary(_, a, b) | jsast::Expr::Index(a, b) => {
            expr_contains_bigint(a) || expr_contains_bigint(b)
        }
        jsast::Expr::Cond(c, t, f) => {
            expr_contains_bigint(c) || expr_contains_bigint(t) || expr_contains_bigint(f)
        }
        jsast::Expr::Array(elems) => elems.iter().any(|e| expr_contains_bigint(e.expr())),
        jsast::Expr::Object(entries) => entries.iter().any(|(_, v)| expr_contains_bigint(v)),
        jsast::Expr::Call(callee, args) | jsast::Expr::New(callee, args) => {
            expr_contains_bigint(callee) || args.iter().any(|a| expr_contains_bigint(a.expr()))
        }
        jsast::Expr::Arrow(_, jsast::ArrowBody::Expr(body)) => expr_contains_bigint(body),
        _ => false,
    }
}
