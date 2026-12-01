//! Full-featured React 19 + Vite example written in 100% safe Rust with `mires-react`.
//!
//! Demonstrates:
//! - Pure-Rust domain logic (`Todo`, `Filter`, `filter_todos`, `remaining_count`) tested natively
//!   with `cargo test`
//! - `#[component]` function components with typestate required props, optional `Option<T>` prop
//!   omission, `children: ReactNode`, `Callback<T>`, and `rsx!` fragments (`<>...</>`)
//! - Typed React 19 hooks (`use_state` backed by zero-serialization `HostBox<Vec<Todo>>`,
//!   `use_memo`, `use_ref`, `use_effect`, `use_id`) and copyable `StateSetter`
//! - HTML/ARIA attribute normalization (`class` -> `className`, `for` -> `htmlFor`, `data-*`,
//!   `aria-*`) and typed synthetic events (`MouseEvent`, `ChangeEvent`, `FormEvent`)
//! - Client mounting (`mountApp`), Server-Side Rendering (`renderAppHtml`), and React Fast Refresh
//!   HMR via `vite-plugin-mires`

#![forbid(unsafe_code)]
#![deny(warnings)]

use mires::js_export;
use mires_react::prelude::*;

/// A single todo item stored directly inside a `HostBox`-backed React state `Vec<Todo>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Todo {
    pub id: u32,
    pub title: String,
    pub done: bool,
}

/// Active visibility filter for the todo list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    All,
    Active,
    Done,
}

/// Returns the default seed items for a fresh app mount.
#[must_use]
pub fn initial_todos() -> Vec<Todo> {
    vec![
        Todo {
            id: 1,
            title: String::from("Compile Rust to native ESM"),
            done: true,
        },
        Todo {
            id: 2,
            title: String::from("Preserve state with React Fast Refresh"),
            done: false,
        },
    ]
}

/// Filters `todos` according to `filter`, preserving original ordering.
#[must_use]
pub fn filter_todos<'a>(todos: &'a [Todo], filter: Filter) -> Vec<&'a Todo> {
    todos
        .iter()
        .filter(|todo| match filter {
            Filter::All => true,
            Filter::Active => !todo.done,
            Filter::Done => todo.done,
        })
        .collect()
}

/// Counts how many todos are not yet completed.
#[must_use]
pub fn remaining_count(todos: &[Todo]) -> usize {
    todos.iter().filter(|todo| !todo.done).count()
}

/// Appends a trimmed todo item if `raw_title` is non-empty, returning the updated list.
#[must_use]
pub fn add_todo(todos: &[Todo], id: u32, raw_title: &str) -> Option<Vec<Todo>> {
    let title = raw_title.trim();
    if title.is_empty() {
        return None;
    }
    let mut next = todos.to_vec();
    next.push(Todo {
        id,
        title: title.to_owned(),
        done: false,
    });
    Some(next)
}

/// Returns a new todo list with the `done` flag toggled on `id`.
#[must_use]
pub fn toggle_todo(todos: &[Todo], id: u32) -> Vec<Todo> {
    todos
        .iter()
        .cloned()
        .map(|mut todo| {
            if todo.id == id {
                todo.done = !todo.done;
            }
            todo
        })
        .collect()
}

/// Returns a new todo list with item `id` removed.
#[must_use]
pub fn remove_todo(todos: &[Todo], id: u32) -> Vec<Todo> {
    todos.iter().filter(|todo| todo.id != id).cloned().collect()
}

/// Reusable card container showcasing optional `Option<String>` prop omission, `children`,
/// and `rsx!` fragments (`<>...</>`).
#[component]
fn Card(title: String, subtitle: Option<String>, children: ReactNode) -> Element {
    rsx! {
        <section class="card" data-testid="card">
            <>
                <header class="card-header">
                    <h2>{title}</h2>
                    {subtitle.map(|text| rsx! { <p class="card-subtitle">{text}</p> })}
                </header>
                <div class="card-body">{children}</div>
            </>
        </section>
    }
}

/// Interactive counter panel demonstrating `use_state`, `use_memo`, `use_ref`, `use_effect`,
/// and copyable `StateSetter` handlers without `.clone()` noise.
#[component]
fn CounterPanel(initial: i32) -> Element {
    let (count, set_count) = use_state(move || initial);
    let current = count.get();
    let doubled = use_memo(move || current * 2, current);
    let render_count = use_ref(|| 0_u32);
    let renders = render_count.with_mut(|n| {
        *n += 1;
        *n
    });
    let effect_runs = use_ref(|| 0_u32);
    let effect_runs_for_effect = effect_runs.clone();
    use_effect(
        move || {
            effect_runs_for_effect.with_mut(|n| *n += 1);
        },
        current,
    );
    let committed_effects = effect_runs.get();

    rsx! {
        <div class="counter-panel" data-testid="counter-panel">
            <p class="counter-readout">
                <span data-testid="counter-value">{current}</span>
                " (doubled: "
                <strong data-testid="counter-doubled">{doubled.get()}</strong>
                ")"
            </p>
            <p class="counter-meta">
                "Renders: "
                <span data-testid="counter-renders">{renders}</span>
                " · Effects: "
                <span data-testid="counter-effects">{committed_effects}</span>
            </p>
            <div class="counter-actions">
                <button
                    type="button"
                    data-testid="counter-dec"
                    on_click={move |_| set_count.update(|n| *n - 1)}
                >
                    "-"
                </button>
                <button
                    type="button"
                    data-testid="counter-inc"
                    on_click={move |_| set_count.update(|n| *n + 1)}
                >
                    "+"
                </button>
                <button
                    type="button"
                    data-testid="counter-reset"
                    on_click={move |_| set_count.set(initial)}
                >
                    "Reset"
                </button>
            </div>
        </div>
    }
}

/// Single keyed todo row demonstrating `Callback<u32>` props, `class` -> `className`,
/// `aria-checked`, and typed `on_change` / `on_click` event handlers.
#[component]
fn TodoRow(
    id: u32,
    title: String,
    done: bool,
    on_toggle: Callback<u32>,
    on_remove: Callback<u32>,
) -> Element {
    let row_class = if done { "todo-row is-done" } else { "todo-row" };
    let row_testid = format!("todo-row-{id}");
    let toggle_testid = format!("todo-toggle-{id}");
    let remove_testid = format!("todo-remove-{id}");

    rsx! {
        <li class={row_class} data-testid={row_testid} aria-checked={done}>
            <label class="todo-item">
                <input
                    type="checkbox"
                    checked={done}
                    data-testid={toggle_testid}
                    on_change={move |_| on_toggle.emit(id)}
                />
                <span class="todo-title">{title}</span>
            </label>
            <button
                type="button"
                class="todo-remove"
                data-testid={remove_testid}
                on_click={move |_| on_remove.emit(id)}
            >
                "Remove"
            </button>
        </li>
    }
}

/// Root React 19 application component exported directly to JavaScript/TypeScript.
#[component(export)]
pub fn App() -> Element {
    let (todos, set_todos) = use_state(initial_todos);
    let (draft, set_draft) = use_state(String::new);
    let (next_id, set_next_id) = use_state(|| 3_u32);
    let (filter, set_filter) = use_state(|| Filter::All);
    let input_id = use_id();

    let on_toggle = Callback::new(move |id: u32| {
        set_todos.update(move |items| toggle_todo(items, id));
    });
    let on_remove = Callback::new(move |id: u32| {
        set_todos.update(move |items| remove_todo(items, id));
    });

    let current_draft = draft.get();
    let current_next_id = next_id.get();
    let current_filter = filter.get();
    let remaining = todos.with(|items| remaining_count(items));

    let todo_rows: Vec<Element> = todos.with(|items| {
        filter_todos(items, current_filter)
            .into_iter()
            .map(|todo| {
                rsx! {
                    <TodoRow
                        key={todo.id}
                        id={todo.id}
                        title={todo.title.clone()}
                        done={todo.done}
                        on_toggle={on_toggle.clone()}
                        on_remove={on_remove.clone()}
                    />
                }
            })
            .collect()
    });

    let submit_draft = current_draft.clone();
    let on_submit = move |e: FormEvent| {
        e.prevent_default();
        let trimmed = submit_draft.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        let allocated_id = current_next_id;
        set_todos.update(move |items| {
            add_todo(items, allocated_id, &trimmed).unwrap_or_else(|| items.clone())
        });
        set_next_id.update(|id| *id + 1);
        set_draft.set(String::new());
    };

    let all_class = if current_filter == Filter::All {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };
    let active_class = if current_filter == Filter::Active {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };
    let done_class = if current_filter == Filter::Done {
        "filter-btn is-active"
    } else {
        "filter-btn"
    };

    rsx! {
        <main class="app-shell" data-testid="app-shell">
            <header class="app-header">
                <h1 data-testid="app-heading">"Mires + React 19"</h1>
                <p class="app-tagline">"Pure Rust components compiled directly to native ESM"</p>
            </header>

            <div class="card-grid">
                <Card title="Counter">
                    <CounterPanel initial={0} />
                </Card>

                <Card title="Todos" subtitle="Stored in Rust Vec<Todo> via HostBox">
                    <form class="todo-form" data-testid="todo-form" on_submit={on_submit}>
                        <label for={input_id.clone()} class="todo-label">"New task"</label>
                        <div class="todo-input-row">
                            <input
                                id={input_id}
                                type="text"
                                class="todo-input"
                                data-testid="todo-input"
                                placeholder="Add a Rust-powered todo..."
                                value={current_draft}
                                on_change={move |e| set_draft.set(e.target_value())}
                            />
                            <button type="submit" class="todo-submit" data-testid="todo-submit">
                                "Add"
                            </button>
                        </div>
                    </form>

                    <div class="todo-toolbar">
                        <span class="todo-remaining" data-testid="todo-remaining">
                            {format!("{remaining} remaining")}
                        </span>
                        <div class="filter-group">
                            <button
                                type="button"
                                class={all_class}
                                data-testid="filter-all"
                                on_click={move |_| set_filter.set(Filter::All)}
                            >
                                "All"
                            </button>
                            <button
                                type="button"
                                class={active_class}
                                data-testid="filter-active"
                                on_click={move |_| set_filter.set(Filter::Active)}
                            >
                                "Active"
                            </button>
                            <button
                                type="button"
                                class={done_class}
                                data-testid="filter-done"
                                on_click={move |_| set_filter.set(Filter::Done)}
                            >
                                "Done"
                            </button>
                        </div>
                    </div>

                    <ul class="todo-list" data-testid="todo-list">
                        {todo_rows}
                    </ul>
                </Card>
            </div>
        </main>
    }
}

/// Renders `<App />` to an HTML string using `react-dom/server`'s `renderToString`.
#[js_export(rename_all = "camelCase")]
pub fn render_app_html() -> String {
    render_to_string(rsx! { <App /> })
}

/// Mounts `<App />` into `container` via `react-dom/client`'s `createRoot` and returns the `Root`.
#[js_export(rename_all = "camelCase")]
pub fn mount_app(container: mires_web::Element) -> Root {
    let root = create_root(container);
    root.render(rsx! { <App /> });
    root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_todos_respects_all_active_and_done() {
        let items = initial_todos();
        assert_eq!(filter_todos(&items, Filter::All).len(), 2);

        let active = filter_todos(&items, Filter::Active);
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].id, 2);

        let done = filter_todos(&items, Filter::Done);
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].id, 1);
    }

    #[test]
    fn remaining_count_tracks_incomplete_items() {
        let items = initial_todos();
        assert_eq!(remaining_count(&items), 1);

        let all_done = toggle_todo(&items, 2);
        assert_eq!(remaining_count(&all_done), 0);

        let none_done = toggle_todo(&items, 1);
        assert_eq!(remaining_count(&none_done), 2);
    }

    #[test]
    fn add_toggle_and_remove_todo_are_pure_and_trim_input() {
        let items = initial_todos();
        assert!(add_todo(&items, 3, "   \t\n ").is_none());

        let with_new = add_todo(&items, 3, "  Ship Wave 5B  ").expect("non-empty title");
        assert_eq!(with_new.len(), 3);
        assert_eq!(with_new[2].id, 3);
        assert_eq!(with_new[2].title, "Ship Wave 5B");
        assert!(!with_new[2].done);
        assert_eq!(remaining_count(&with_new), 2);

        let toggled = toggle_todo(&with_new, 3);
        assert!(toggled[2].done);
        assert_eq!(remaining_count(&toggled), 1);

        let removed = remove_todo(&toggled, 3);
        assert_eq!(removed, items);
    }
}
