//! What a list item is made of, under the same stateful parent.

use mires_react::prelude::*;

use crate::common::{bump, edit_at, seed, ActionRow, Item, N};

#[component]
fn ToggleRow(id: u32, label: String, selected: bool) -> Element {
    let (open, set_open) = use_state(|| false);
    let is_open = open.get();
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{label}</td>
            <td>
                <button
                    data-act={format!("open-{id}")}
                    on_click={move |_| set_open.update(|v| !*v)}
                >
                    {if is_open { "-" } else { "+" }}
                </button>
            </td>
        </tr>
    }
}

#[component(export)]
pub fn ItemStateful() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <ToggleRow
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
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
pub fn ItemCallbacks() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let on_bump = Callback::new(move |id: u32| set_items.update(move |list| bump(list, id, 1)));

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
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
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 7) % N)}>
                "select"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn ItemCallbacksApart() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let on_bump = Callback::new(move |id: u32| set_items.update(move |list| bump(list, id, 1)));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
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
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 7) % N)}>
                "select"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component]
fn StructRow(item: Item, selected: bool) -> Element {
    let Item { id, label, score } = item;
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{label}</td>
            <td>{score}</td>
        </tr>
    }
}

#[component(export)]
pub fn ItemStructProp() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <StructRow key={item.id} item={item.clone()} selected={item.id == current} />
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

#[component]
fn FieldRow(item: Item, selected: bool) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{item.id}</td>
            <td>{item.label}</td>
            <td>{item.score}</td>
        </tr>
    }
}

#[component(export)]
pub fn ItemStructFields() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <FieldRow key={item.id} item={item.clone()} selected={item.id == current} />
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct Tagged {
    id: u32,
    tags: Vec<String>,
}

fn seed_tagged(count: u32) -> Vec<Tagged> {
    (0..count)
        .map(|id| Tagged {
            id,
            tags: vec![format!("t{}", id % 3), format!("g{}", id % 7)],
        })
        .collect()
}

fn tag_at(items: &[Tagged], index: usize) -> Vec<Tagged> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if i == index {
                let mut tags = item.tags.clone();
                tags.push(String::from("x"));
                Tagged { id: item.id, tags }
            } else {
                item.clone()
            }
        })
        .collect()
}

#[component]
fn TagRow(id: u32, tags: Vec<String>, selected: bool) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{tags.join(" ")}</td>
        </tr>
    }
}

#[component(export)]
pub fn ItemCollectionProp() -> Element {
    let (items, set_items) = use_state(|| seed_tagged(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <TagRow
                        key={item.id}
                        id={item.id}
                        tags={item.tags.clone()}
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
            <button data-act="edit" on_click={move |_| set_items.update(|list| tag_at(list, 3))}>
                "edit"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
    Open,
    Done,
    Blocked,
}

impl Status {
    fn of(score: u32) -> Self {
        match score % 3 {
            0 => Self::Open,
            1 => Self::Done,
            _ => Self::Blocked,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::Done => "done",
            Self::Blocked => "blocked",
        }
    }
}

#[component]
fn NoteRow(id: u32, note: Option<String>, selected: bool) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{note.unwrap_or_default()}</td>
        </tr>
    }
}

#[component(export)]
pub fn ItemOptionProp() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <NoteRow
                        key={item.id}
                        id={item.id}
                        note={item.score.is_multiple_of(2).then(|| item.label.clone())}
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

#[component]
fn StatusRow(id: u32, status: Status, selected: bool) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{status.name()}</td>
        </tr>
    }
}

#[component(export)]
pub fn ItemEnumProp() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <StatusRow
                        key={item.id}
                        id={item.id}
                        status={Status::of(item.score)}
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

#[component]
fn Card(title: String, selected: bool, children: ReactNode) -> Element {
    rsx! {
        <li data-m="row" class={if selected { "sel" } else { "" }}>
            <b>{title}</b>
            {children}
        </li>
    }
}

#[component(export)]
pub fn ItemChildren() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let cards: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Card key={item.id} title={item.label.clone()} selected={item.id == current}>
                        <span>{item.score}</span>
                    </Card>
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
            <ul>{cards}</ul>
        </section>
    }
}

extern_components! {
    module = "react-memo-host";

    pub fn HostBadge(id: u32, label: String, selected: bool);
}

#[component(export)]
pub fn ItemExternComponent() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let badges: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <HostBadge
                        key={item.id}
                        id={item.id}
                        label={item.label.clone()}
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
            <ul>{badges}</ul>
        </section>
    }
}
