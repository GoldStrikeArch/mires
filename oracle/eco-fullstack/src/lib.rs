//! End-to-end full-stack Mires ecosystem benchmark exercising all four ecosystem crates together:
//! `mires-react`, `mires-react-macro`, `mires-web`, and `mires-bindgen`.

#![forbid(unsafe_code)]
#![deny(warnings)]

#[rustfmt::skip]
mod metrics_kit;

use mires::prelude::*;
use mires_react::prelude::*;

use crate::metrics_kit::{
    default_bucket, format_badge, BaseMetricsOptions, MetricsOptions, MetricsRecorder,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskItem {
    pub id: u32,
    pub title: String,
    pub weight: u32,
    pub done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskFilter {
    All,
    Active,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetricsSummary {
    pub total_tasks: u32,
    pub active_tasks: u32,
    pub done_tasks: u32,
    pub weighted_score: u32,
}

#[must_use]
pub fn seed_tasks(count: usize) -> Vec<TaskItem> {
    const LABELS: [&str; 4] = [
        "Compile SSR bundle",
        "Verify DOM bindings",
        "Check bindgen FFI",
        "Measure telemetry",
    ];
    (0..count)
        .map(|idx| {
            let id = (idx as u32) + 1;
            let base = LABELS[idx % LABELS.len()];
            TaskItem {
                id,
                title: format!("{base} #{id}"),
                weight: ((idx % 5) as u32) + 1,
                done: idx % 3 == 0,
            }
        })
        .collect()
}

#[must_use]
pub fn filter_tasks(tasks: &[TaskItem], filter: TaskFilter) -> Vec<&TaskItem> {
    tasks
        .iter()
        .filter(|task| match filter {
            TaskFilter::All => true,
            TaskFilter::Active => !task.done,
            TaskFilter::Done => task.done,
        })
        .collect()
}

#[must_use]
pub fn add_task(tasks: &[TaskItem], id: u32, raw_title: &str) -> Option<Vec<TaskItem>> {
    let title = raw_title.trim();
    if title.is_empty() {
        return None;
    }
    let mut next = tasks.to_vec();
    next.push(TaskItem {
        id,
        title: title.to_owned(),
        weight: ((title.len() as u32) % 5) + 1,
        done: false,
    });
    Some(next)
}

#[must_use]
pub fn toggle_task(tasks: &[TaskItem], id: u32) -> Vec<TaskItem> {
    tasks
        .iter()
        .cloned()
        .map(|mut task| {
            if task.id == id {
                task.done = !task.done;
            }
            task
        })
        .collect()
}

#[must_use]
pub fn remove_task(tasks: &[TaskItem], id: u32) -> Vec<TaskItem> {
    tasks.iter().filter(|task| task.id != id).cloned().collect()
}

#[must_use]
pub fn summarize_metrics(tasks: &[TaskItem], samples: &[f64]) -> MetricsSummary {
    let total_tasks = tasks.len() as u32;
    let done_tasks = tasks.iter().filter(|t| t.done).count() as u32;
    let active_tasks = total_tasks - done_tasks;
    let task_weight: u32 = tasks
        .iter()
        .map(|t| if t.done { t.weight * 2 } else { t.weight })
        .sum();
    let sample_bonus: u32 = samples.iter().map(|v| (*v as u32).saturating_mul(3)).sum();
    MetricsSummary {
        total_tasks,
        active_tasks,
        done_tasks,
        weighted_score: task_weight.saturating_add(sample_bonus),
    }
}

#[component]
fn MetricCard(
    title: String,
    subtitle: Option<String>,
    badge: String,
    children: ReactNode,
) -> Element {
    rsx! {
        <section class="metric-card" data-testid="metric-card">
            <>
                <header class="metric-card-header">
                    <h2>{title}</h2>
                    <span class="metric-badge" data-testid="metric-badge">{badge}</span>
                    {subtitle.map(|text| rsx! { <p class="metric-subtitle">{text}</p> })}
                </header>
                <div class="metric-card-body">{children}</div>
            </>
        </section>
    }
}

#[component]
fn TaskRow(
    id: u32,
    title: String,
    weight: u32,
    done: bool,
    on_toggle: Callback<u32>,
    on_remove: Callback<u32>,
) -> Element {
    let row_class = if done { "task-row is-done" } else { "task-row" };
    let row_testid = format!("task-row-{id}");
    let toggle_testid = format!("task-toggle-{id}");
    let remove_testid = format!("task-remove-{id}");

    rsx! {
        <li class={row_class} data-testid={row_testid} aria-checked={done}>
            <label class="task-label">
                <input
                    type="checkbox"
                    checked={done}
                    data-testid={toggle_testid}
                    on_change={move |_| on_toggle.emit(id)}
                />
                <span class="task-title">{title}</span>
                <span class="task-weight">{format!("w{weight}")}</span>
            </label>
            <button
                type="button"
                class="task-remove"
                data-testid={remove_testid}
                on_click={move |_| on_remove.emit(id)}
            >
                "Remove"
            </button>
        </li>
    }
}

#[component(export)]
pub fn Dashboard(initial_rows: u32) -> Element {
    let (tasks, set_tasks) = use_state(move || seed_tasks(initial_rows as usize));
    let (draft, set_draft) = use_state(String::new);
    let (next_id, set_next_id) = use_state(move || initial_rows + 1);
    let (filter, set_filter) = use_state(|| TaskFilter::All);
    let (counter, set_counter) = use_state(|| 0_i32);

    let current_counter = counter.get();
    let boosted = use_memo(move || current_counter * 3 + 7, current_counter);
    let render_count = use_ref(|| 0_u32);
    let renders = render_count.with_mut(|n| {
        *n += 1;
        *n
    });

    let on_toggle = Callback::new(move |id: u32| {
        set_tasks.update(move |items| toggle_task(items, id));
    });
    let on_remove = Callback::new(move |id: u32| {
        set_tasks.update(move |items| remove_task(items, id));
    });

    let current_draft = draft.get();
    let current_next_id = next_id.get();
    let current_filter = filter.get();
    let summary = tasks.with(|items| summarize_metrics(items, &[f64::from(current_counter)]));

    let visible_rows: Vec<Element> = tasks.with(|items| {
        filter_tasks(items, current_filter)
            .into_iter()
            .map(|task| {
                rsx! {
                    <TaskRow
                        key={task.id}
                        id={task.id}
                        title={task.title.clone()}
                        weight={task.weight}
                        done={task.done}
                        on_toggle={on_toggle.clone()}
                        on_remove={on_remove.clone()}
                    />
                }
            })
            .collect()
    });
    let has_rows = !visible_rows.is_empty();

    let submit_draft = current_draft.clone();
    let on_submit = move |e: FormEvent| {
        e.prevent_default();
        let trimmed = submit_draft.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        let allocated_id = current_next_id;
        set_tasks.update(move |items| {
            add_task(items, allocated_id, &trimmed).unwrap_or_else(|| items.clone())
        });
        set_next_id.update(|id| *id + 1);
        set_draft.set(String::new());
    };

    let all_class = if current_filter == TaskFilter::All {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };
    let active_class = if current_filter == TaskFilter::Active {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };
    let done_class = if current_filter == TaskFilter::Done {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };

    rsx! {
        <main class="eco-dashboard" data-testid="eco-dashboard">
            <header class="eco-header">
                <h1 data-testid="eco-heading">"Mires Full-Stack Ecosystem"</h1>
                <p class="eco-meta">
                    <span data-testid="dashboard-renders">{renders}</span>
                    " · "
                    <span data-testid="dashboard-score">{summary.weighted_score}</span>
                </p>
            </header>

            <div class="eco-grid">
                <MetricCard title="Telemetry Counter" badge={format!("x{}", boosted.get())}>
                    <div class="counter-box" data-testid="counter-box">
                        <span data-testid="counter-value">{current_counter}</span>
                        <strong data-testid="counter-boosted">{boosted.get()}</strong>
                        <button
                            type="button"
                            class="counter-btn"
                            data-testid="counter-inc"
                            on_click={move |_| set_counter.update(|n| *n + 1)}
                        >
                            "+"
                        </button>
                    </div>
                </MetricCard>

                <MetricCard
                    title="Task Queue"
                    subtitle="HostBox<Vec<TaskItem>> state"
                    badge={format!("{}/{}", summary.done_tasks, summary.total_tasks)}
                >
                    <form class="task-form" data-testid="task-form" on_submit={on_submit}>
                        <label for="task-draft-input" class="task-form-label">"New task"</label>
                        <input
                            id="task-draft-input"
                            type="text"
                            class="task-input"
                            data-testid="task-input"
                            value={current_draft}
                            on_change={move |e| set_draft.set(e.target_value())}
                        />
                        <button type="submit" class="task-submit" data-testid="task-submit">
                            "Add"
                        </button>
                    </form>

                    <div class="task-filters">
                        <span data-testid="task-active-count">{format!("{} active", summary.active_tasks)}</span>
                        <button
                            type="button"
                            class={all_class}
                            data-testid="filter-all"
                            on_click={move |_| set_filter.set(TaskFilter::All)}
                        >
                            "All"
                        </button>
                        <button
                            type="button"
                            class={active_class}
                            data-testid="filter-active"
                            on_click={move |_| set_filter.set(TaskFilter::Active)}
                        >
                            "Active"
                        </button>
                        <button
                            type="button"
                            class={done_class}
                            data-testid="filter-done"
                            on_click={move |_| set_filter.set(TaskFilter::Done)}
                        >
                            "Done"
                        </button>
                    </div>

                    {if has_rows {
                        rsx! { <ul class="task-list" data-testid="task-list">{visible_rows}</ul> }
                    } else {
                        rsx! { <p class="empty-state" data-testid="empty-state">"No matching tasks"</p> }
                    }}
                </MetricCard>
            </div>
        </main>
    }
}

#[js_export(rename_all = "camelCase")]
pub fn render_dashboard_ssr(rows: u32) -> String {
    render_to_string(rsx! { <Dashboard initial_rows={rows} /> })
}

#[js_export(rename_all = "camelCase")]
pub fn mount_dashboard(container: mires_web::Element) -> Root {
    let root = create_root(container);
    root.render(rsx! { <Dashboard initial_rows={4} /> });
    root
}

#[js_export(rename_all = "camelCase")]
pub struct EcosystemReport {
    pub viewport_width: f64,
    pub created_tag: String,
    pub created_role: String,
    pub created_text: String,
    pub stored_value: String,
    pub host_last_metric: String,
    pub recorder_name: String,
    pub recorder_version: String,
    pub default_bucket: String,
    pub sample_count: f64,
    pub record_total: f64,
    pub first_tag: Option<String>,
    pub missing_tag: Option<String>,
    pub badge: String,
    pub callback_sum: f64,
    pub weighted_score: u32,
}

#[js_export(rename_all = "camelCase")]
pub fn run_web_and_bindgen_pipeline(host: mires_web::Element) -> EcosystemReport {
    let win = mires_web::window();
    let viewport_width = win.inner_width();
    let doc = win.document();

    let card = doc.create_element("article");
    card.set_attribute("data-role", "telemetry-card");
    card.set_attribute("aria-live", "polite");
    card.set_text_content("Mires Web DOM active");
    host.append_element(card);

    let bucket = default_bucket().to_rust_string();
    let stored_value = if let Some(storage) = win.local_storage() {
        let payload = format!("bucket={bucket};w={viewport_width}");
        if storage.set("eco:telemetry", &payload).is_ok() {
            storage.get("eco:telemetry").unwrap_or_default()
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    let seen = HostBox::new(0.0_f64);
    let seen_cb = seen.clone();
    let on_sample = JsFn::new(move |val: f64| {
        seen_cb.with_mut(|total| *total += val);
    });

    let opts = MetricsOptions::builder()
        .name(JsString::new("fullstack-recorder"))
        .bucket(Some(JsString::new(&bucket)))
        .strict(Some(true))
        .on_sample(Some(on_sample))
        .build();
    BaseMetricsOptions::from(opts).set_namespace(Some(JsString::new("eco")));

    let recorder = MetricsRecorder::new(host, opts);
    let samples = [12.5_f64, 18.0_f64, 9.5_f64];
    let c1 = recorder.record("ssr", samples[0]);
    let c2 = recorder.record("dom", samples[1]);
    let c3 = recorder.record("ffi", samples[2]);

    let sample_count = recorder.count();
    let record_total = c1 + c2 + c3;
    let first_tag = recorder.find_tag(0.0).map(|s| s.to_rust_string());
    let missing_tag = recorder.find_tag(99.0).map(|s| s.to_rust_string());
    let recorder_name = recorder.name().to_rust_string();
    let recorder_version = MetricsRecorder::version().to_rust_string();
    let badge = format_badge("ECO", &["react", "web", "bindgen"]).to_rust_string();
    let callback_sum = seen.get_cloned();

    let created_tag = card.tag_name();
    let created_role = card.get_attribute("data-role").unwrap_or_default();
    let created_text = card.text_content();
    let host_last_metric = host.get_attribute("data-last-metric").unwrap_or_default();

    let summary = summarize_metrics(&seed_tasks(6), &samples);

    EcosystemReport {
        viewport_width,
        created_tag,
        created_role,
        created_text,
        stored_value,
        host_last_metric,
        recorder_name,
        recorder_version,
        default_bucket: bucket,
        sample_count,
        record_total,
        first_tag,
        missing_tag,
        badge,
        callback_sum,
        weighted_score: summary.weighted_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_and_filter_tasks_are_deterministic() {
        let tasks = seed_tasks(6);
        assert_eq!(tasks.len(), 6);
        assert_eq!(filter_tasks(&tasks, TaskFilter::All).len(), 6);
        assert_eq!(filter_tasks(&tasks, TaskFilter::Done).len(), 2);
        assert_eq!(filter_tasks(&tasks, TaskFilter::Active).len(), 4);
    }

    #[test]
    fn add_toggle_and_remove_task_preserve_immutability() {
        let tasks = seed_tasks(3);
        assert!(add_task(&tasks, 4, "  \t\n ").is_none());

        let added = add_task(&tasks, 4, "  Ship eco-fullstack  ").expect("valid task");
        assert_eq!(added.len(), 4);
        assert_eq!(added[3].id, 4);
        assert_eq!(added[3].title, "Ship eco-fullstack");
        assert!(!added[3].done);

        let toggled = toggle_task(&added, 4);
        assert!(toggled[3].done);

        let removed = remove_task(&toggled, 4);
        assert_eq!(removed, tasks);
    }

    #[test]
    fn summarize_metrics_accumulates_weights_and_samples() {
        let tasks = seed_tasks(4);
        let summary = summarize_metrics(&tasks, &[10.0, 20.0]);
        assert_eq!(summary.total_tasks, 4);
        assert_eq!(summary.done_tasks, 2);
        assert_eq!(summary.active_tasks, 2);
        assert!(summary.weighted_score > 90);
    }
}
