//! Mires-React 1:1 port of the 4 complex React Compiler benchmark scenarios:
//! 1. `AnalyticsDashboard` — 500-row filterable/sortable grid + per-region p95 stats + chrome toggles
//! 2. `FileTreeExplorer` — 341-node 4-level recursive component tree + subtree rollups + status tick
//! 3. `SpreadsheetGrid` — 25x12 (300-cell) reactive formula engine + active-cell cursor
//! 4. `CheckoutValidator` — Multi-field checkout rule engine + React Context currency switcher
//!
//! Compile with default features for idiomatic zero-manual-memo `mires-react` (matching the
//! unannotated JSX fed to React Compiler), or with `--features memo` to enable `use_memo`
//! boundaries around derived data & subtrees.

#![forbid(unsafe_code)]
#![deny(warnings)]

use std::cell::Cell;

use mires::{js, js_export, js_once, JsValue};
use mires_react::prelude::*;

thread_local! {
    static COUNTERS_ENABLED: Cell<bool> = const { Cell::new(false) };
}

#[js_export(name = "setRenderCounters")]
pub fn set_render_counters(counters: JsValue) {
    let enabled = !counters.is_null() && !counters.is_undefined();
    COUNTERS_ENABLED.with(|c| c.set(enabled));
    js!(globalThis.__miresBenchCounters = #{counters});
}

#[inline(never)]
fn bump_js_counter(name: &str) {
    js!(r#"(() => {
  const c = globalThis.__miresBenchCounters;
  if (c != null) {
    const k = #{name};
    c[k] = (c[k] || 0) + 1;
  }
})()"#);
}

#[inline]
fn bump_counter(name: &str) {
    if COUNTERS_ENABLED.with(Cell::get) {
        bump_js_counter(name);
    }
}

// ============================================================================
// Scenario 1: Analytics Data Grid & Filterable Dashboard (500 rows)
// ============================================================================

const REGIONS: [&str; 3] = ["US", "EU", "APAC"];
const CATEGORIES: [&str; 4] = ["Compute", "Storage", "Network", "AI"];

#[derive(Clone, Debug)]
struct AnalyticsRow {
    id: i32,
    title: String,
    region: &'static str,
    category: &'static str,
    amount_cents: i32,
    latency_ms: i32,
    score: i32,
    active: bool,
}

#[derive(Clone, Copy, Debug)]
struct RegionStat {
    name: &'static str,
    count: i32,
    revenue: i32,
}

#[derive(Clone, Debug)]
struct AnalyticsView {
    rows: Vec<AnalyticsRow>,
    total_revenue: i32,
    active_count: i32,
    p95: i32,
    avg_score: i32,
    regions: [RegionStat; 3],
}

fn build_analytics_dataset() -> Vec<AnalyticsRow> {
    let mut rows = Vec::with_capacity(500);
    for i in 0_i32..500 {
        let id = i + 1;
        let region = REGIONS[(i % 3) as usize];
        let category = CATEGORIES[((i * 7 + 3) % 4) as usize];
        let amount_cents = 1250 + ((i * 7919 + 104_729) % 98_750);
        let latency_ms = 12 + ((i * 3571 + 17) % 480);
        let score = 40 + ((i * 101 + 13) % 61);
        let active = (i * 5 + 1) % 4 != 0;
        let title = format!("{category} node-{id} ({region})");
        rows.push(AnalyticsRow {
            id,
            title,
            region,
            category,
            amount_cents,
            latency_ms,
            score,
            active,
        });
    }
    rows
}

fn format_cents(cents: i32) -> String {
    let dollars = cents / 100;
    let rem = cents % 100;
    if rem < 10 {
        format!("${dollars}.0{rem}")
    } else {
        format!("${dollars}.{rem}")
    }
}

fn compute_analytics(
    rows: &[AnalyticsRow],
    query: &str,
    region_filter: &str,
    sort_by: &str,
) -> AnalyticsView {
    let q = query.trim().to_ascii_lowercase();
    let mut filtered: Vec<AnalyticsRow> = Vec::with_capacity(rows.len());
    for r in rows {
        if region_filter != "ALL" && r.region != region_filter {
            continue;
        }
        if !q.is_empty() && !r.title.to_ascii_lowercase().contains(&q) {
            continue;
        }
        filtered.push(r.clone());
    }

    match sort_by {
        "amount" => {
            filtered.sort_by(|a, b| b.amount_cents.cmp(&a.amount_cents).then(a.id.cmp(&b.id)))
        }
        "latency" => filtered.sort_by(|a, b| a.latency_ms.cmp(&b.latency_ms).then(a.id.cmp(&b.id))),
        _ => filtered.sort_by(|a, b| b.score.cmp(&a.score).then(a.id.cmp(&b.id))),
    }

    let mut total_revenue = 0_i32;
    let mut active_count = 0_i32;
    let mut score_sum = 0_i32;
    let mut latencies = Vec::with_capacity(filtered.len());
    let mut reg_counts = [0_i32; 3];
    let mut reg_rev = [0_i32; 3];

    for r in &filtered {
        total_revenue += r.amount_cents;
        if r.active {
            active_count += 1;
        }
        score_sum += r.score;
        latencies.push(r.latency_ms);
        let r_idx = if r.region == "US" {
            0
        } else if r.region == "EU" {
            1
        } else {
            2
        };
        reg_counts[r_idx] += 1;
        reg_rev[r_idx] += r.amount_cents;
    }

    latencies.sort_unstable();
    let p95 = if latencies.is_empty() {
        0
    } else {
        let idx = ((latencies.len() * 95) / 100).min(latencies.len() - 1);
        latencies[idx]
    };
    let avg_score = if filtered.is_empty() {
        0
    } else {
        score_sum / (filtered.len() as i32)
    };

    AnalyticsView {
        rows: filtered,
        total_revenue,
        active_count,
        p95,
        avg_score,
        regions: [
            RegionStat {
                name: "US",
                count: reg_counts[0],
                revenue: reg_rev[0],
            },
            RegionStat {
                name: "EU",
                count: reg_counts[1],
                revenue: reg_rev[1],
            },
            RegionStat {
                name: "APAC",
                count: reg_counts[2],
                revenue: reg_rev[2],
            },
        ],
    }
}

#[component]
fn StatCard(label: &'static str, value: String, test_id: &'static str) -> Element {
    bump_counter("StatCard");
    rsx! {
        <div class="stat-card" data-testid={test_id}>
            <span class="stat-label">{label}</span>
            <strong class="stat-value">{value}</strong>
        </div>
    }
}

#[component]
fn RegionBreakdown(regions: [RegionStat; 3], total_revenue: i32) -> Element {
    bump_counter("RegionBreakdown");
    let items: Vec<Element> = regions
        .iter()
        .map(|reg| {
            let pct = if total_revenue == 0 {
                0
            } else {
                (i64::from(reg.revenue) * 100 / i64::from(total_revenue)) as i32
            };
            let pct_label = format!("{pct}%");
            let rev_label = format_cents(reg.revenue);
            rsx! {
                <li key={reg.name} class="region-item" data-region={reg.name}>
                    <span class="region-name">{reg.name}</span>
                    <span class="region-count">{reg.count}</span>
                    <span class="region-rev">{rev_label}</span>
                    <span class="region-pct">{pct_label}</span>
                </li>
            }
        })
        .collect();
    rsx! {
        <ul class="region-list" data-testid="region-breakdown">
            {items}
        </ul>
    }
}

#[component]
fn DataRow(row: AnalyticsRow, selected: bool, on_select: Callback<i32>) -> Element {
    bump_counter("DataRow");
    let cls = if selected {
        "data-row is-selected"
    } else {
        "data-row"
    };
    let row_id = row.id;
    let amount_str = format_cents(row.amount_cents);
    let lat_str = format!("{}ms", row.latency_ms);
    let status_str = if row.active { "active" } else { "idle" };
    rsx! {
        <tr class={cls} data-row-id={row_id} aria-selected={selected}>
            <td class="col-id">{row_id}</td>
            <td class="col-title">{row.title}</td>
            <td class="col-region">{row.region}</td>
            <td class="col-cat">{row.category}</td>
            <td class="col-amount">{amount_str}</td>
            <td class="col-lat">{lat_str}</td>
            <td class="col-score">{row.score}</td>
            <td class="col-status">{status_str}</td>
            <td class="col-act">
                <button
                    type="button"
                    data-select-id={row_id}
                    on_click={move |_| on_select.emit(row_id)}
                >
                    "Select"
                </button>
            </td>
        </tr>
    }
}

#[component(export)]
pub fn AnalyticsDashboard() -> Element {
    bump_counter("AnalyticsDashboard");
    let (dataset, _set_dataset) = use_state(build_analytics_dataset);
    let (query, set_query) = use_state(|| String::new());
    let (region_filter, set_region_filter) = use_state(|| "ALL");
    let (sort_by, set_sort_by) = use_state(|| "amount");
    let (dark_theme, set_dark_theme) = use_state(|| false);
    let (sidebar_open, set_sidebar_open) = use_state(|| true);
    let (selected_id, set_selected_id) = use_state(|| -1_i32);

    let q_val = query.get();
    let reg_val = region_filter.get();
    let sort_val = sort_by.get();
    let dark_val = dark_theme.get();
    let sidebar_val = sidebar_open.get();
    let sel_val = selected_id.get();

    let handle_select = Callback::new(move |id: i32| {
        set_selected_id.set(id);
    });

    #[cfg(feature = "memo")]
    let (row_count, sidebar_el, stat_grid_el, table_el) = {
        let ds_for_memo = dataset.clone();
        let q_for_memo = q_val.clone();
        let view_memo = use_memo(
            move || {
                ds_for_memo.with(|rows| compute_analytics(rows, &q_for_memo, reg_val, sort_val))
            },
            (q_val.as_str(), reg_val, sort_val),
        );
        let row_count = view_memo.with(|v| v.rows.len() as i32);

        let vm_side = view_memo.clone();
        let sidebar_el = use_memo(
            move || {
                let (regions, total_rev) = vm_side.with(|v| (v.regions.clone(), v.total_revenue));
                rsx! { <RegionBreakdown regions={regions} total_revenue={total_rev} /> }
            },
            &view_memo,
        )
        .get();

        let vm_stats = view_memo.clone();
        let stat_grid_el = use_memo(
            move || {
                let (rev, active, p95, avg) = vm_stats.with(|v| {
                    (
                        format_cents(v.total_revenue),
                        format!("{}", v.active_count),
                        format!("{}ms", v.p95),
                        format!("{}", v.avg_score),
                    )
                });
                rsx! {
                    <section class="stat-grid">
                        <StatCard label="Revenue" value={rev} test_id="stat-rev" />
                        <StatCard label="Active" value={active} test_id="stat-active" />
                        <StatCard label="P95" value={p95} test_id="stat-p95" />
                        <StatCard label="AvgScore" value={avg} test_id="stat-score" />
                    </section>
                }
            },
            &view_memo,
        )
        .get();

        let vm_tbl = view_memo.clone();
        let table_el = use_memo(
            move || {
                let row_els: Vec<Element> = vm_tbl.with(|v| {
                    v.rows
                        .iter()
                        .map(|row| {
                            let is_sel = row.id == sel_val;
                            let cb = handle_select.clone();
                            rsx! {
                                <DataRow key={row.id} row={row.clone()} selected={is_sel} on_select={cb} />
                            }
                        })
                        .collect()
                });
                rsx! {
                    <table class="data-table">
                        <tbody>{row_els}</tbody>
                    </table>
                }
            },
            (&view_memo, sel_val),
        )
        .get();

        (row_count, sidebar_el, stat_grid_el, table_el)
    };

    #[cfg(not(feature = "memo"))]
    let (row_count, sidebar_el, stat_grid_el, table_el) = {
        let view = dataset.with(|rows| compute_analytics(rows, &q_val, reg_val, sort_val));
        let row_count = view.rows.len() as i32;
        let sidebar_el = rsx! {
            <RegionBreakdown regions={view.regions} total_revenue={view.total_revenue} />
        };
        let rev = format_cents(view.total_revenue);
        let active = format!("{}", view.active_count);
        let p95 = format!("{}ms", view.p95);
        let avg = format!("{}", view.avg_score);
        let stat_grid_el = rsx! {
            <section class="stat-grid">
                <StatCard label="Revenue" value={rev} test_id="stat-rev" />
                <StatCard label="Active" value={active} test_id="stat-active" />
                <StatCard label="P95" value={p95} test_id="stat-p95" />
                <StatCard label="AvgScore" value={avg} test_id="stat-score" />
            </section>
        };
        let row_els: Vec<Element> = view
            .rows
            .into_iter()
            .map(|row| {
                let id = row.id;
                let is_sel = id == sel_val;
                let cb = handle_select.clone();
                rsx! {
                    <DataRow key={id} row={row} selected={is_sel} on_select={cb} />
                }
            })
            .collect();
        let table_el = rsx! {
            <table class="data-table">
                <tbody>{row_els}</tbody>
            </table>
        };
        (row_count, sidebar_el, stat_grid_el, table_el)
    };

    let root_class = if dark_val {
        "dashboard theme-dark"
    } else {
        "dashboard theme-light"
    };
    let sidebar_class = if sidebar_val {
        "sidebar is-open"
    } else {
        "sidebar is-closed"
    };

    rsx! {
        <div class={root_class} data-testid="analytics-dashboard">
            <header class="dash-toolbar">
                <h1>"Analytics Grid"</h1>
                <span data-testid="row-count">{row_count}</span>
                <span data-testid="selected-id">{sel_val}</span>
                <button type="button" data-action="toggle-theme" on_click={move |_| set_dark_theme.update(|d| !*d)}>
                    "Theme"
                </button>
                <button type="button" data-action="toggle-sidebar" on_click={move |_| set_sidebar_open.update(|o| !*o)}>
                    "Sidebar"
                </button>
                <button type="button" data-action="sort-amount" on_click={move |_| set_sort_by.set("amount")}>
                    "SortAmount"
                </button>
                <button type="button" data-action="sort-latency" on_click={move |_| set_sort_by.set("latency")}>
                    "SortLatency"
                </button>
                <button type="button" data-action="sort-score" on_click={move |_| set_sort_by.set("score")}>
                    "SortScore"
                </button>
                <button type="button" data-action="region-all" on_click={move |_| set_region_filter.set("ALL")}>
                    "All"
                </button>
                <button type="button" data-action="region-us" on_click={move |_| set_region_filter.set("US")}>
                    "US"
                </button>
                <button type="button" data-action="region-eu" on_click={move |_| set_region_filter.set("EU")}>
                    "EU"
                </button>
                <button type="button" data-action="query-ai" on_click={move |_| set_query.set(String::from("AI"))}>
                    "QueryAI"
                </button>
                <button type="button" data-action="query-clear" on_click={move |_| set_query.set(String::new())}>
                    "QueryClear"
                </button>
            </header>
            <aside class={sidebar_class} data-testid="dash-sidebar">
                {sidebar_el}
            </aside>
            {stat_grid_el}
            {table_el}
        </div>
    }
}

// ============================================================================
// Scenario 2: Deep Recursive File Tree Explorer (341 nodes, 4 levels deep)
// ============================================================================

const LANGS: [&str; 4] = ["rs", "ts", "js", "md"];

#[derive(Clone, Debug)]
struct RawTreeNode {
    id: i32,
    name: String,
    is_dir: bool,
    bytes: i32,
    errors: i32,
    children: Vec<RawTreeNode>,
}

#[derive(Clone, Debug)]
struct TreeSummary {
    id: i32,
    name: String,
    is_dir: bool,
    total_bytes: i32,
    total_errors: i32,
    file_count: i32,
    collapsed: bool,
    children: Vec<TreeSummary>,
}

fn build_file_tree() -> RawTreeNode {
    fn make_node(next_id: &mut i32, name: String, depth: i32) -> RawTreeNode {
        let id = *next_id;
        *next_id += 1;
        if depth == 4 {
            let bytes = 400 + ((id * 173 + 29) % 9600);
            let errors = if id % 7 == 0 { (id % 3) + 1 } else { 0 };
            let lang = LANGS[(id % 4) as usize];
            return RawTreeNode {
                id,
                name: format!("{name}.{lang}"),
                is_dir: false,
                bytes,
                errors,
                children: Vec::new(),
            };
        }
        let mut children = Vec::with_capacity(4);
        for i in 0..4 {
            let child_name = match depth {
                0 => format!("pkg-{i}"),
                1 => format!("mod-{i}"),
                2 => format!("sub-{i}"),
                _ => format!("file-{i}"),
            };
            children.push(make_node(next_id, child_name, depth + 1));
        }
        RawTreeNode {
            id,
            name,
            is_dir: true,
            bytes: 0,
            errors: 0,
            children,
        }
    }
    let mut next_id = 1_i32;
    make_node(&mut next_id, String::from("workspace"), 0)
}

fn summarize_tree(node: &RawTreeNode, q: &str, collapsed_id: i32) -> Option<TreeSummary> {
    let self_match = q.is_empty() || node.name.to_ascii_lowercase().contains(q);
    if !node.is_dir {
        if !self_match {
            return None;
        }
        return Some(TreeSummary {
            id: node.id,
            name: node.name.clone(),
            is_dir: false,
            total_bytes: node.bytes,
            total_errors: node.errors,
            file_count: 1,
            collapsed: false,
            children: Vec::new(),
        });
    }
    let collapsed = node.id == collapsed_id;
    let mut total_bytes = 0_i32;
    let mut total_errors = 0_i32;
    let mut file_count = 0_i32;
    let mut kept = Vec::new();
    for child in &node.children {
        if let Some(sub) = summarize_tree(child, q, collapsed_id) {
            total_bytes += sub.total_bytes;
            total_errors += sub.total_errors;
            file_count += sub.file_count;
            kept.push(sub);
        }
    }
    if kept.is_empty() && !self_match {
        return None;
    }
    Some(TreeSummary {
        id: node.id,
        name: node.name.clone(),
        is_dir: true,
        total_bytes,
        total_errors,
        file_count,
        collapsed,
        children: if collapsed { Vec::new() } else { kept },
    })
}

#[component]
fn StatusBar(tick: i32, total_bytes: i32, total_errors: i32, file_count: i32) -> Element {
    bump_counter("StatusBar");
    rsx! {
        <div class="tree-status" data-testid="tree-status">
            <span data-testid="tree-tick">{tick}</span>
            <span data-testid="tree-files">{file_count}</span>
            <span data-testid="tree-bytes">{total_bytes}</span>
            <span data-testid="tree-errors">{total_errors}</span>
        </div>
    }
}

#[component]
fn TreeNode(node: TreeSummary, depth: i32, on_toggle: Callback<i32>) -> Element {
    bump_counter("TreeNode");
    let cls = if node.is_dir {
        "tree-node is-dir"
    } else {
        "tree-node is-file"
    };
    let node_id = node.id;
    let bytes_label = format!("{}B", node.total_bytes);
    let err_el = if node.total_errors > 0 {
        let err_label = format!("!{}", node.total_errors);
        Some(rsx! { <span class="tree-err">{err_label}</span> })
    } else {
        None
    };
    let toggle_el = if node.is_dir {
        let toggle_cb = on_toggle.clone();
        let sym = if node.collapsed { "+" } else { "-" };
        Some(rsx! {
            <button type="button" data-toggle-node={node_id} on_click={move |_| toggle_cb.emit(node_id)}>
                {sym}
            </button>
        })
    } else {
        None
    };
    let children_el = if !node.children.is_empty() {
        let items: Vec<Element> = node
            .children
            .into_iter()
            .map(|child| {
                let cid = child.id;
                let cb = on_toggle.clone();
                rsx! { <TreeNode key={cid} node={child} depth={depth + 1} on_toggle={cb} /> }
            })
            .collect();
        Some(rsx! { <ul class="tree-children">{items}</ul> })
    } else {
        None
    };

    rsx! {
        <li class={cls} data-node-id={node_id} data-depth={depth}>
            <div class="tree-row">
                <span class="tree-name">{node.name}</span>
                <span class="tree-bytes">{bytes_label}</span>
                {err_el}
                {toggle_el}
            </div>
            {children_el}
        </li>
    }
}

#[component(export)]
pub fn FileTreeExplorer() -> Element {
    bump_counter("FileTreeExplorer");
    let (root, _set_root) = use_state(build_file_tree);
    let (tick, set_tick) = use_state(|| 0_i32);
    let (filter_term, set_filter_term) = use_state(|| String::new());
    let (collapsed_id, set_collapsed_id) = use_state(|| -1_i32);

    let tick_val = tick.get();
    let filter_val = filter_term.get();
    let collapsed_val = collapsed_id.get();

    let handle_toggle = Callback::new(move |id: i32| {
        set_collapsed_id.update(move |prev| if *prev == id { -1 } else { id });
    });

    #[cfg(feature = "memo")]
    let (total_bytes, total_errors, file_count, tree_el) = {
        let root_for_memo = root.clone();
        let filter_for_memo = filter_val.clone();
        let summary_memo = use_memo(
            move || {
                let q = filter_for_memo.trim().to_ascii_lowercase();
                root_for_memo.with(|r| summarize_tree(r, &q, collapsed_val))
            },
            (filter_val.as_str(), collapsed_val),
        );
        let (tb, te, fc) = summary_memo.with(|opt| match opt {
            Some(s) => (s.total_bytes, s.total_errors, s.file_count),
            None => (0, 0, 0),
        });
        let sm_for_el = summary_memo.clone();
        let tree_el = use_memo(
            move || {
                let inner = sm_for_el.with(|opt| {
                    opt.as_ref().map(|s| {
                        let cb = handle_toggle.clone();
                        rsx! { <TreeNode node={s.clone()} depth={0} on_toggle={cb} /> }
                    })
                });
                rsx! { <ul class="tree-root">{inner}</ul> }
            },
            &summary_memo,
        )
        .get();
        (tb, te, fc, tree_el)
    };

    #[cfg(not(feature = "memo"))]
    let (total_bytes, total_errors, file_count, tree_el) = {
        let q = filter_val.trim().to_ascii_lowercase();
        let summary = root.with(|r| summarize_tree(r, &q, collapsed_val));
        let (tb, te, fc) = match &summary {
            Some(s) => (s.total_bytes, s.total_errors, s.file_count),
            None => (0, 0, 0),
        };
        let inner =
            summary.map(|s| rsx! { <TreeNode node={s} depth={0} on_toggle={handle_toggle} /> });
        let tree_el = rsx! { <ul class="tree-root">{inner}</ul> };
        (tb, te, fc, tree_el)
    };

    rsx! {
        <div class="file-explorer" data-testid="file-explorer">
            <header class="explorer-bar">
                <StatusBar
                    tick={tick_val}
                    total_bytes={total_bytes}
                    total_errors={total_errors}
                    file_count={file_count}
                />
                <button type="button" data-action="tick" on_click={move |_| set_tick.update(|t| *t + 1)}>
                    "Tick"
                </button>
                <button type="button" data-action="filter-mod2" on_click={move |_| set_filter_term.set(String::from("mod-2"))}>
                    "FilterMod2"
                </button>
                <button type="button" data-action="filter-rs" on_click={move |_| set_filter_term.set(String::from(".rs"))}>
                    "FilterRs"
                </button>
                <button type="button" data-action="filter-clear" on_click={move |_| set_filter_term.set(String::new())}>
                    "FilterClear"
                </button>
                <button type="button" data-action="collapse-2" on_click={move |_| set_collapsed_id.set(2)}>
                    "CollapsePkg0"
                </button>
                <button type="button" data-action="expand-all" on_click={move |_| set_collapsed_id.set(-1)}>
                    "ExpandAll"
                </button>
            </header>
            {tree_el}
        </div>
    }
}

// ============================================================================
// Scenario 3: Reactive 25x12 Spreadsheet & Formula Engine (300 cells)
// ============================================================================

const SHEET_ROWS: usize = 25;
const SHEET_COLS: usize = 12;

#[derive(Clone, Debug)]
struct SheetRowData {
    row_index: i32,
    vals: [i32; SHEET_COLS],
}

#[derive(Clone, Debug)]
struct SheetData {
    rows: Vec<SheetRowData>,
    col_totals: [i32; SHEET_COLS],
    grand_total: i32,
}

fn evaluate_sheet(revision: i32) -> SheetData {
    let mut rows = Vec::with_capacity(SHEET_ROWS);
    let mut col_totals = [0_i32; SHEET_COLS];
    let mut grand_total = 0_i32;

    for r in 0..SHEET_ROWS {
        let mut vals = [0_i32; SHEET_COLS];
        let mut row_sum = 0_i32;
        for c in 0..8 {
            let v = (((r as i32) * 13 + (c as i32) * 7 + revision * 3 + 5) % 97) + 10;
            vals[c] = v * 100;
            row_sum += vals[c];
        }
        vals[8] = row_sum;
        let row_avg = row_sum / 8;
        vals[9] = row_avg;
        let weighted = (row_sum * 115) / 100 - (vals[0] * 25) / 100;
        vals[10] = weighted;
        let denom = if row_avg > 100 { row_avg } else { 100 };
        vals[11] = (weighted * 100) / denom;

        for c in 0..SHEET_COLS {
            col_totals[c] += vals[c];
        }
        grand_total += weighted;
        rows.push(SheetRowData {
            row_index: r as i32,
            vals,
        });
    }

    SheetData {
        rows,
        col_totals,
        grand_total,
    }
}

fn format_fixed2(hundredths: i32) -> String {
    let neg = hundredths < 0;
    let abs = if neg { -hundredths } else { hundredths };
    let whole = abs / 100;
    let frac = abs % 100;
    let sign = if neg { "-" } else { "" };
    if frac < 10 {
        format!("{sign}{whole}.0{frac}")
    } else {
        format!("{sign}{whole}.{frac}")
    }
}

#[component]
fn FormulaBar(active_cell: i32, val: i32, grand_total: i32) -> Element {
    bump_counter("FormulaBar");
    let r = active_cell / (SHEET_COLS as i32);
    let c = active_cell % (SHEET_COLS as i32);
    let coord = format!("R{r}C{c}");
    let val_str = format_fixed2(val);
    let formula = match c {
        0..=7 => format!("={val_str}"),
        8 => format!("=SUM(R{r}C0:R{r}C7)"),
        9 => format!("=AVG(R{r}C0:R{r}C7)"),
        10 => String::from("=C8*1.15-C0*0.25"),
        _ => String::from("=C10/MAX(C9,1)"),
    };
    let grand_str = format_fixed2(grand_total);
    rsx! {
        <div class="formula-bar" data-testid="formula-bar">
            <span data-testid="active-coord">{coord}</span>
            <span data-testid="active-formula">{formula}</span>
            <span data-testid="active-val">{val_str}</span>
            <span data-testid="grand-total">{grand_str}</span>
        </div>
    }
}

#[component]
fn SheetCell(
    cell_id: i32,
    value: i32,
    is_formula: bool,
    active: bool,
    on_focus: Callback<i32>,
) -> Element {
    bump_counter("SheetCell");
    let cls = if active {
        "sheet-cell is-active"
    } else if is_formula {
        "sheet-cell is-formula"
    } else {
        "sheet-cell"
    };
    let label = format_fixed2(value);
    rsx! {
        <td class={cls} data-cell-id={cell_id} on_click={move |_| on_focus.emit(cell_id)}>
            {label}
        </td>
    }
}

#[component]
fn SheetRow(row: SheetRowData, active_cell: i32, on_focus: Callback<i32>) -> Element {
    bump_counter("SheetRow");
    let row_index = row.row_index;
    let cells: Vec<Element> = row
        .vals
        .iter()
        .enumerate()
        .map(|(c, &val)| {
            let cell_id = row_index * (SHEET_COLS as i32) + (c as i32);
            let cb = on_focus.clone();
            rsx! {
                <SheetCell
                    key={c as i32}
                    cell_id={cell_id}
                    value={val}
                    is_formula={c >= 8}
                    active={cell_id == active_cell}
                    on_focus={cb}
                />
            }
        })
        .collect();
    rsx! {
        <tr class="sheet-row" data-row={row_index}>
            {cells}
        </tr>
    }
}

#[component(export)]
pub fn SpreadsheetGrid() -> Element {
    bump_counter("SpreadsheetGrid");
    let (revision, set_revision) = use_state(|| 0_i32);
    let (active_cell, set_active_cell) = use_state(|| 0_i32);

    let rev_val = revision.get();
    let active_val = active_cell.get();

    let handle_focus = Callback::new(move |cell_id: i32| {
        set_active_cell.set(cell_id);
    });

    #[cfg(feature = "memo")]
    let (active_cell_val, grand_total, body_rows, footer_el) = {
        let sheet_memo = use_memo(move || evaluate_sheet(rev_val), rev_val);
        let r_idx = (active_val as usize) / SHEET_COLS;
        let c_idx = (active_val as usize) % SHEET_COLS;
        let (acv, gt) = sheet_memo.with(|s| (s.rows[r_idx].vals[c_idx], s.grand_total));
        let body_rows: Vec<Element> = sheet_memo.with(|s| {
            s.rows
                .iter()
                .map(|row| {
                    let cb = handle_focus.clone();
                    rsx! {
                        <SheetRow key={row.row_index} row={row.clone()} active_cell={active_val} on_focus={cb} />
                    }
                })
                .collect()
        });
        let sm_foot = sheet_memo.clone();
        let footer_el = use_memo(
            move || {
                let cols: Vec<Element> = sm_foot.with(|s| {
                    s.col_totals
                        .iter()
                        .enumerate()
                        .map(|(c, &tot)| {
                            let label = format_fixed2(tot);
                            rsx! { <td key={c as i32} class="col-total">{label}</td> }
                        })
                        .collect()
                });
                rsx! {
                    <tfoot>
                        <tr class="sheet-footer">{cols}</tr>
                    </tfoot>
                }
            },
            &sheet_memo,
        )
        .get();
        (acv, gt, body_rows, footer_el)
    };

    #[cfg(not(feature = "memo"))]
    let (active_cell_val, grand_total, body_rows, footer_el) = {
        let sheet = evaluate_sheet(rev_val);
        let r_idx = (active_val as usize) / SHEET_COLS;
        let c_idx = (active_val as usize) % SHEET_COLS;
        let acv = sheet.rows[r_idx].vals[c_idx];
        let gt = sheet.grand_total;
        let body_rows: Vec<Element> = sheet
            .rows
            .into_iter()
            .map(|row| {
                let r = row.row_index;
                let cb = handle_focus.clone();
                rsx! {
                    <SheetRow key={r} row={row} active_cell={active_val} on_focus={cb} />
                }
            })
            .collect();
        let cols: Vec<Element> = sheet
            .col_totals
            .iter()
            .enumerate()
            .map(|(c, &tot)| {
                let label = format_fixed2(tot);
                rsx! { <td key={c as i32} class="col-total">{label}</td> }
            })
            .collect();
        let footer_el = rsx! {
            <tfoot>
                <tr class="sheet-footer">{cols}</tr>
            </tfoot>
        };
        (acv, gt, body_rows, footer_el)
    };

    let total_cells = (SHEET_ROWS * SHEET_COLS) as i32;
    rsx! {
        <div class="spreadsheet" data-testid="spreadsheet">
            <header class="sheet-controls">
                <FormulaBar active_cell={active_val} val={active_cell_val} grand_total={grand_total} />
                <button type="button" data-action="recalc" on_click={move |_| set_revision.update(|r| *r + 1)}>
                    "Recalc"
                </button>
                <button
                    type="button"
                    data-action="move-cursor"
                    on_click={move |_| set_active_cell.update(move |c| (*c + 13) % total_cells)}
                >
                    "MoveCursor"
                </button>
            </header>
            <table class="sheet-table">
                <tbody>{body_rows}</tbody>
                {footer_el}
            </table>
        </div>
    }
}

// ============================================================================
// Scenario 4: Multi-Field Validated Checkout + Live Rule Engine + Context
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Currency {
    code: &'static str,
    symbol: &'static str,
    rate_pct: i32,
}

impl Currency {
    const fn usd() -> Self {
        Self {
            code: "USD",
            symbol: "$",
            rate_pct: 100,
        }
    }
    const fn eur() -> Self {
        Self {
            code: "EUR",
            symbol: "E",
            rate_pct: 92,
        }
    }
}

fn currency_context() -> Context<Currency> {
    js_once(|| create_context(Currency::usd()))
}

#[derive(Clone, Copy, Debug)]
struct LineItem {
    sku: &'static str,
    name: &'static str,
    unit_cents: i32,
}

const LINE_ITEMS: [LineItem; 4] = [
    LineItem {
        sku: "CORE-1",
        name: "Compiler License",
        unit_cents: 19_900,
    },
    LineItem {
        sku: "EDGE-2",
        name: "Edge Runtime Pack",
        unit_cents: 8_900,
    },
    LineItem {
        sku: "PRO-3",
        name: "Profiler Addon",
        unit_cents: 4_900,
    },
    LineItem {
        sku: "SUP-4",
        name: "Priority Support",
        unit_cents: 14_900,
    },
];

#[derive(Clone, Debug)]
struct CheckoutForm {
    customer: String,
    email: String,
    country: &'static str,
    coupon: &'static str,
    tax_id: String,
    token: String,
    express: bool,
    qtys: [i32; 4],
}

#[derive(Clone, Debug)]
struct CheckoutEvaluation {
    errors: Vec<&'static str>,
    entropy: i32,
    subtotal_cents: i32,
    discount_cents: i32,
    tax_cents: i32,
    shipping_cents: i32,
    total_cents: i32,
    valid: bool,
}

fn validate_email(s: &str) -> bool {
    let Some(at) = s.find('@') else {
        return false;
    };
    if at == 0 {
        return false;
    }
    let after = &s[at + 1..];
    match after.find('.') {
        Some(dot_rel) => dot_rel >= 1 && (at + 1 + dot_rel + 2) <= s.len(),
        None => false,
    }
}

fn luhn_check(digits: &str) -> bool {
    let mut sum = 0_i32;
    let mut count = 0_i32;
    let mut dbl = false;
    for &b in digits.as_bytes().iter().rev() {
        if b.is_ascii_digit() {
            let mut d = i32::from(b - b'0');
            if dbl {
                d *= 2;
                if d > 9 {
                    d -= 9;
                }
            }
            sum += d;
            dbl = !dbl;
            count += 1;
        }
    }
    count >= 8 && sum % 10 == 0
}

fn password_entropy_score(pw: &str) -> i32 {
    let mut lower = false;
    let mut upper = false;
    let mut digit = false;
    let mut sym = false;
    for &b in pw.as_bytes() {
        if b.is_ascii_lowercase() {
            lower = true;
        } else if b.is_ascii_uppercase() {
            upper = true;
        } else if b.is_ascii_digit() {
            digit = true;
        } else {
            sym = true;
        }
    }
    let classes = i32::from(lower) + i32::from(upper) + i32::from(digit) + i32::from(sym);
    ((pw.len() as i32) * 4 + classes * 15).min(100)
}

fn evaluate_checkout(form: &CheckoutForm) -> CheckoutEvaluation {
    let mut errors = Vec::new();
    if form.customer.trim().len() < 2 {
        errors.push("Customer name too short");
    }
    if !validate_email(&form.email) {
        errors.push("Invalid email");
    }
    if !luhn_check(&form.tax_id) {
        errors.push("Invalid tax checksum");
    }
    let entropy = password_entropy_score(&form.token);
    if entropy < 60 {
        errors.push("Weak API token");
    }

    let mut subtotal_cents = 0_i32;
    for i in 0..LINE_ITEMS.len() {
        subtotal_cents += LINE_ITEMS[i].unit_cents * form.qtys[i];
    }

    let discount_pct = match form.coupon {
        "MIRES20" => 20,
        "SAVE10" => 10,
        "" => 0,
        _ => {
            errors.push("Unknown coupon");
            0
        }
    };

    let discount_cents = (subtotal_cents * discount_pct) / 100;
    let after_discount = subtotal_cents - discount_cents;
    let tax_rate = match form.country {
        "DE" => 19,
        "GB" => 20,
        _ => 8,
    };
    let tax_cents = (after_discount * tax_rate) / 100;
    let shipping_cents = if form.express {
        2500
    } else if after_discount >= 30_000 {
        0
    } else {
        900
    };
    let total_cents = after_discount + tax_cents + shipping_cents;
    let valid = errors.is_empty();

    CheckoutEvaluation {
        errors,
        entropy,
        subtotal_cents,
        discount_cents,
        tax_cents,
        shipping_cents,
        total_cents,
        valid,
    }
}

fn format_money(cents: i32, currency: Currency) -> String {
    let converted = (cents * currency.rate_pct) / 100;
    let whole = converted / 100;
    let rem = converted % 100;
    let sym = currency.symbol;
    if rem < 10 {
        format!("{sym}{whole}.0{rem}")
    } else {
        format!("{sym}{whole}.{rem}")
    }
}

#[component]
fn LineItemRow(item: LineItem, qty: i32, on_inc: Callback<()>) -> Element {
    bump_counter("LineItemRow");
    let ctx = currency_context();
    let currency = use_context(&ctx).get();
    let total = format_money(item.unit_cents * qty, currency);
    rsx! {
        <li class="line-item" data-sku={item.sku}>
            <span class="item-name">{item.name}</span>
            <span class="item-qty">{qty}</span>
            <span class="item-total">{total}</span>
            <button type="button" data-inc-sku={item.sku} on_click={move |_| on_inc.emit(())}>
                "+1"
            </button>
        </li>
    }
}

#[component]
fn InvoiceSummary(evaluation: CheckoutEvaluation) -> Element {
    bump_counter("InvoiceSummary");
    let ctx = currency_context();
    let currency = use_context(&ctx).get();
    let sub = format_money(evaluation.subtotal_cents, currency);
    let disc = format_money(evaluation.discount_cents, currency);
    let tax = format_money(evaluation.tax_cents, currency);
    let ship = format_money(evaluation.shipping_cents, currency);
    let total = format_money(evaluation.total_cents, currency);
    let valid_str = if evaluation.valid { "valid" } else { "invalid" };
    let err_els: Vec<Element> = evaluation
        .errors
        .iter()
        .enumerate()
        .map(|(idx, &err)| rsx! { <li key={idx as i32} class="error-item">{err}</li> })
        .collect();

    rsx! {
        <section class="invoice-summary" data-testid="invoice-summary">
            <div data-testid="inv-currency">{currency.code}</div>
            <div data-testid="inv-subtotal">{sub}</div>
            <div data-testid="inv-discount">{disc}</div>
            <div data-testid="inv-tax">{tax}</div>
            <div data-testid="inv-shipping">{ship}</div>
            <strong data-testid="inv-total">{total}</strong>
            <span data-testid="inv-entropy">{evaluation.entropy}</span>
            <span data-testid="inv-valid">{valid_str}</span>
            <ul class="error-list">{err_els}</ul>
        </section>
    }
}

#[component(export)]
pub fn CheckoutValidator() -> Element {
    bump_counter("CheckoutValidator");
    let (form, set_form) = use_state(|| CheckoutForm {
        customer: String::from("Ada Lovelace"),
        email: String::from("ada@analytical.io"),
        country: "US",
        coupon: "SAVE10",
        tax_id: String::from("79927398713"),
        token: String::from("Mires#2026!Secure"),
        express: false,
        qtys: [1, 2, 1, 1],
    });
    let (use_eur, set_use_eur) = use_state(|| false);

    let currency = if use_eur.get() {
        Currency::eur()
    } else {
        Currency::usd()
    };

    #[cfg(feature = "memo")]
    let evaluation = {
        let form_for_memo = form.clone();
        use_memo(move || form_for_memo.with(evaluate_checkout), &form).get()
    };
    #[cfg(not(feature = "memo"))]
    let evaluation = form.with(evaluate_checkout);

    let qtys = form.with(|f| f.qtys);
    let line_els: Vec<Element> = LINE_ITEMS
        .iter()
        .enumerate()
        .map(|(idx, &item)| {
            let on_inc = Callback::new(move |()| {
                set_form.update(move |prev| {
                    let mut next = prev.clone();
                    next.qtys[idx] = (next.qtys[idx] % 5) + 1;
                    next
                });
            });
            rsx! { <LineItemRow key={item.sku} item={item} qty={qtys[idx]} on_inc={on_inc} /> }
        })
        .collect();

    let ctx = currency_context();
    ctx.provider(
        currency,
        rsx! {
            <div class="checkout" data-testid="checkout">
                <header class="checkout-controls">
                    <button type="button" data-action="toggle-currency" on_click={move |_| set_use_eur.update(|e| !*e)}>
                        "ToggleCurrency"
                    </button>
                    <button
                        type="button"
                        data-action="cycle-coupon"
                        on_click={move |_| {
                            set_form.update(|p| {
                                let mut next = p.clone();
                                next.coupon = match p.coupon {
                                    "SAVE10" => "MIRES20",
                                    "MIRES20" => "BAD",
                                    _ => "SAVE10",
                                };
                                next
                            });
                        }}
                    >
                        "CycleCoupon"
                    </button>
                    <button
                        type="button"
                        data-action="toggle-express"
                        on_click={move |_| {
                            set_form.update(|p| {
                                let mut next = p.clone();
                                next.express = !p.express;
                                next
                            });
                        }}
                    >
                        "ToggleExpress"
                    </button>
                    <button
                        type="button"
                        data-action="cycle-country"
                        on_click={move |_| {
                            set_form.update(|p| {
                                let mut next = p.clone();
                                next.country = match p.country {
                                    "US" => "DE",
                                    "DE" => "GB",
                                    _ => "US",
                                };
                                next
                            });
                        }}
                    >
                        "CycleCountry"
                    </button>
                    <button
                        type="button"
                        data-action="bump-item-0"
                        on_click={move |_| {
                            set_form.update(|p| {
                                let mut next = p.clone();
                                next.qtys[0] = (next.qtys[0] % 5) + 1;
                                next
                            });
                        }}
                    >
                        "Bump0"
                    </button>
                </header>
                <ul class="line-items">{line_els}</ul>
                <InvoiceSummary evaluation={evaluation} />
            </div>
        },
    )
}

// ============================================================================
// SSR exports matching JS
// ============================================================================

#[js_export(name = "renderS1")]
pub fn render_s1() -> String {
    render_to_string(rsx! { <AnalyticsDashboard /> })
}

#[js_export(name = "renderS2")]
pub fn render_s2() -> String {
    render_to_string(rsx! { <FileTreeExplorer /> })
}

#[js_export(name = "renderS3")]
pub fn render_s3() -> String {
    render_to_string(rsx! { <SpreadsheetGrid /> })
}

#[js_export(name = "renderS4")]
pub fn render_s4() -> String {
    render_to_string(rsx! { <CheckoutValidator /> })
}
