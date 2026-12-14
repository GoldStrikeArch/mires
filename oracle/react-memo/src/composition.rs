//! Siblings, static subtrees, children, context, and hooks that sit next to a list.

use mires_react::prelude::*;

use crate::common::{bump, edit_at, rank, seed, ActionRow, Item, Panel, Row, N};

#[component(export)]
pub fn SiblingsStateful() -> Element {
    let (alpha, set_alpha) = use_state(|| 0_u32);
    let (beta, set_beta) = use_state(|| 0_u32);
    let (gamma, _set_gamma) = use_state(|| 0_u32);

    rsx! {
        <section>
            <button data-act="alpha" on_click={move |_| set_alpha.update(|n| n + 1)}>"alpha"</button>
            <button data-act="beta" on_click={move |_| set_beta.update(|n| n + 1)}>"beta"</button>
            <Panel name="alpha" value={alpha.get()} />
            <Panel name="beta" value={beta.get()} />
            <Panel name="gamma" value={gamma.get()} />
        </section>
    }
}

#[component(export)]
pub fn SiblingsPropParent(alpha: u32, beta: u32, gamma: u32) -> Element {
    rsx! {
        <section>
            <Panel name="alpha" value={alpha} />
            <Panel name="beta" value={beta} />
            <Panel name="gamma" value={gamma} />
        </section>
    }
}

#[component(export)]
pub fn StaticSubtree() -> Element {
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let count = ticks.get();

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <nav data-m="static">
                <ul data-m="static">
                    <li data-m="static">"Home"</li>
                    <li data-m="static">"Docs"</li>
                    <li data-m="static">"Blog"</li>
                </ul>
            </nav>
            <footer data-m="static">
                <p data-m="static">"Fixed footer"</p>
            </footer>
        </section>
    }
}

#[component]
fn Header(columns: Vec<String>) -> Element {
    let cells: Vec<Element> = columns
        .iter()
        .map(|name| rsx! { <th key={name.clone()}>{name.clone()}</th> })
        .collect();
    rsx! { <tr data-m="header">{cells}</tr> }
}

#[component(export)]
pub fn StaticCollectionProp() -> Element {
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let count = ticks.get();
    let columns = vec![
        String::from("id"),
        String::from("label"),
        String::from("score"),
    ];

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <table><thead><Header columns={columns} /></thead></table>
        </section>
    }
}

#[component(export)]
pub fn ConditionalBranch() -> Element {
    let (items, _set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let (open, set_open) = use_state(|| false);
    let current = selected.get();
    let count = ticks.get();
    let is_open = open.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Row
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={item.id == current}
                    />
                }
            })
            .collect()
    });
    let detail = if is_open {
        rsx! { <Panel name="details" value={current} /> }
    } else {
        rsx! { <p data-m="panel">"collapsed"</p> }
    };

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 7) % N)}>
                "select"
            </button>
            <button data-act="toggle" on_click={move |_| set_open.update(|v| !*v)}>"toggle"</button>
            {detail}
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component]
fn Frame(title: String, children: ReactNode) -> Element {
    rsx! {
        <fieldset data-m="frame">
            <legend>{title}</legend>
            {children}
        </fieldset>
    }
}

#[component(export)]
pub fn ChildrenPassthrough() -> Element {
    let (items, _set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let (revision, set_revision) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();
    let rev = revision.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Row
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={item.id == current}
                    />
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 7) % N)}>
                "select"
            </button>
            <button data-act="retitle" on_click={move |_| set_revision.update(|n| n + 1)}>
                "retitle"
            </button>
            <Frame title={format!("frame {rev}")}>
                <table><tbody>{rows}</tbody></table>
            </Frame>
        </section>
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Settings {
    theme: String,
    density: u32,
}

fn settings_context() -> Context<Settings> {
    mires::js_once(|| {
        create_context(Settings {
            theme: String::from("light"),
            density: 1,
        })
    })
}

#[component]
fn ThemedRow(id: u32, label: String) -> Element {
    let settings = use_context(&settings_context());
    let theme = settings.with(|s| s.theme.clone());
    rsx! {
        <tr data-m="row" class={theme}>
            <td>{id}</td>
            <td>{label}</td>
        </tr>
    }
}

#[component(export)]
pub fn ContextConsumers() -> Element {
    let (dark, set_dark) = use_state(|| false);
    let (density, set_density) = use_state(|| 1_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let count = ticks.get();
    let current_density = density.get();
    let theme = if dark.get() { "dark" } else { "light" };

    let rows: Vec<Element> = (0..N)
        .map(|id| {
            rsx! { <ThemedRow key={id} id={id} label={format!("item {id}")} /> }
        })
        .collect();

    settings_context().provider(
        Settings {
            theme: String::from(theme),
            density: current_density,
        },
        rsx! {
            <section>
                <output>{count}</output>
                <output>{current_density}</output>
                <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>
                    "tick"
                </button>
                <button data-act="density" on_click={move |_| set_density.update(|n| n + 1)}>
                    "density"
                </button>
                <button data-act="theme" on_click={move |_| set_dark.update(|v| !*v)}>
                    "theme"
                </button>
                <table><tbody>{rows}</tbody></table>
            </section>
        },
    )
}

#[derive(Clone, Debug)]
struct Model {
    items: Vec<Item>,
    selected: u32,
    ticks: u32,
}

enum Action {
    Tick,
    Select,
    Bump(u32),
}

fn reduce(model: &Model, action: &Action) -> Model {
    match action {
        Action::Tick => Model {
            ticks: model.ticks + 1,
            ..model.clone()
        },
        Action::Select => Model {
            selected: (model.selected + 7) % N,
            ..model.clone()
        },
        Action::Bump(id) => Model {
            items: bump(&model.items, *id, 1),
            ..model.clone()
        },
    }
}

#[component(export)]
pub fn ReducerDispatch() -> Element {
    let (model, dispatch) = use_reducer(reduce, || Model {
        items: seed(N),
        selected: 0,
        ticks: 0,
    });
    let count = model.with(|m| m.ticks);
    let current = model.with(|m| m.selected);

    let on_bump = Callback::new(move |id: u32| dispatch.dispatch(Action::Bump(id)));

    let rows: Vec<Element> = model.with(|m| {
        m.items
            .iter()
            .map(|item| {
                rsx! {
                    <ActionRow
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={item.id == current}
                        on_bump={on_bump}
                    />
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| dispatch.dispatch(Action::Tick)}>"tick"</button>
            <button data-act="select" on_click={move |_| dispatch.dispatch(Action::Select)}>
                "select"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn EffectAndRef() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let commits = use_ref(|| 0_u32);
    use_effect(move || commits.with_mut(|n| *n += 1), count);

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Row
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={item.id == current}
                    />
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 7) % N)}>
                "select"
            </button>
            <button data-act="edit" on_click={move |_| set_items.update(|list| edit_at(list, 3))}>
                "edit"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn ManualMemo() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (desk, set_desk) = use_state(|| 0_u32);
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current_desk = desk.get();
    let current = selected.get();
    let count = ticks.get();

    let top = use_memo(
        move || items.with(|list| rank(list, current_desk)),
        (items, current_desk),
    );
    let rows: Vec<Element> = top.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Row
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={item.id == current}
                    />
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 5) % N)}>
                "select"
            </button>
            <button data-act="desk" on_click={move |_| set_desk.update(|d| (d + 1) % 5)}>
                "desk"
            </button>
            <button data-act="edit" on_click={move |_| set_items.update(|list| edit_at(list, 0))}>
                "edit"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn HandlerReadsLatest() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (step, set_step) = use_state(|| 1_u32);
    let current_step = step.get();

    let on_bump = Callback::new(move |id: u32| {
        let by = step.get();
        set_items.update(move |list| bump(list, id, by));
    });

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <ActionRow
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
                        score={item.score}
                        selected={false}
                        on_bump={on_bump}
                    />
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{current_step}</output>
            <button data-act="step" on_click={move |_| set_step.update(|n| n + 1)}>"step"</button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}
