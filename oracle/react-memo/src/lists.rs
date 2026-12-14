//! How the parent builds a keyed list of the same pure row.

use mires_react::prelude::*;

use crate::common::{edit_at, remove_at, seed, swap_ends, Item, Row, N};

#[component(export)]
pub fn ListStatefulParent() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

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
            <button data-act="swap" on_click={move |_| set_items.update(|list| swap_ends(list))}>
                "swap"
            </button>
            <button
                data-act="remove"
                on_click={move |_| set_items.update(|list| remove_at(list, 5))}
            >
                "remove"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn ListPropParent(selected: u32, ticks: u32, rev: u32) -> Element {
    let rows: Vec<Element> = (0..N)
        .map(|id| {
            let score = (id * 37) % 101 + if id == 3 { rev } else { 0 };
            rsx! {
                <Row
                    key={id}
                    id={id}
                    label={format!("item {id}")}
                    score={score}
                    selected={id == selected}
                />
            }
        })
        .collect();

    rsx! {
        <section>
            <output>{ticks}</output>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn ListEarlyReturn() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    if items.with(Vec::is_empty) {
        return rsx! { <p>"empty"</p> };
    }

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
pub fn ListRsxFor() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();
    let list = items.get();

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
            <table>
                <tbody>
                    for item in list {
                        <Row
                            key={item.id}
                            id={item.id}
                            label={item.label.clone()}
                            score={item.score}
                            selected={item.id == current}
                        />
                    }
                </tbody>
            </table>
        </section>
    }
}

#[component(export)]
pub fn ListImperativePush() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let list = items.get();
    let mut rows: Vec<Element> = Vec::with_capacity(list.len());
    for item in &list {
        rows.push(rsx! {
            <Row
                key={item.id}
                id={item.id}
                label={item.label.clone()}
                score={item.score}
                selected={item.id == current}
            />
        });
    }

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
pub fn ListFilterMap() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let (even_only, set_even_only) = use_state(|| false);
    let current = selected.get();
    let count = ticks.get();
    let only_even = even_only.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .filter(|item| !only_even || item.score.is_multiple_of(2))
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
            <button data-act="filter" on_click={move |_| set_even_only.update(|v| !*v)}>
                "filter"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component]
fn IndexedRow(index: u32, id: u32, label: String, selected: bool) -> Element {
    let class = if selected {
        "sel"
    } else if index.is_multiple_of(2) {
        "even"
    } else {
        "odd"
    };
    rsx! {
        <tr data-m="row" class={class}>
            <td>{index}</td>
            <td>{id}</td>
            <td>{label}</td>
        </tr>
    }
}

#[component(export)]
pub fn ListEnumerate() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .enumerate()
            .map(|(index, item)| {
                rsx! {
                    <IndexedRow
                        key={item.id}
                        index={index as u32}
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

fn render_row(item: &Item, selected: bool) -> Element {
    rsx! {
        <tr key={item.id} data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{item.id}</td>
            <td>{item.label.clone()}</td>
            <td>{item.score}</td>
        </tr>
    }
}

#[component(export)]
pub fn ListHelperFn() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| render_row(item, item.id == current))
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
pub fn ListInlineItems() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <tr
                        key={item.id}
                        data-m="row"
                        class={if item.id == current { "sel" } else { "" }}
                    >
                        <td>{item.id}</td>
                        <td>{item.label.clone()}</td>
                        <td>{item.score}</td>
                    </tr>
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
pub fn ListInlineHandlers() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                let id = item.id;
                rsx! {
                    <tr key={id} data-m="row" class={if id == current { "sel" } else { "" }}>
                        <td>{id}</td>
                        <td>{item.label.clone()}</td>
                        <td>
                            <button
                                data-act={format!("pick-{id}")}
                                on_click={move |_| set_selected.set(id)}
                            >
                                "pick"
                            </button>
                        </td>
                    </tr>
                }
            })
            .collect()
    });

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="edit" on_click={move |_| set_items.update(|list| edit_at(list, 3))}>
                "edit"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[component(export)]
pub fn ListStringKeys() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                rsx! {
                    <Row
                        key={format!("k{}", item.id)}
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

#[component]
#[expect(
    clippy::too_many_arguments,
    reason = "the scenario is a row with more props than a keyed-cache entry holds"
)]
fn WideRow(
    id: u32,
    selected: bool,
    c00: u32,
    c01: u32,
    c02: u32,
    c03: u32,
    c04: u32,
    c05: u32,
    c06: u32,
    c07: u32,
    c08: u32,
    c09: u32,
    c10: u32,
    c11: u32,
    c12: u32,
    c13: u32,
    c14: u32,
    c15: u32,
    c16: u32,
    c17: u32,
) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{c00}</td>
            <td>{c01}</td>
            <td>{c02}</td>
            <td>{c03}</td>
            <td>{c04}</td>
            <td>{c05}</td>
            <td>{c06}</td>
            <td>{c07}</td>
            <td>{c08}</td>
            <td>{c09}</td>
            <td>{c10}</td>
            <td>{c11}</td>
            <td>{c12}</td>
            <td>{c13}</td>
            <td>{c14}</td>
            <td>{c15}</td>
            <td>{c16}</td>
            <td>{c17}</td>
        </tr>
    }
}

#[component(export)]
pub fn ListWideRow() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let rows: Vec<Element> = items.with(|list| {
        list.iter()
            .map(|item| {
                let s = item.score;
                rsx! {
                    <WideRow
                        key={item.id}
                        id={item.id}
                        selected={item.id == current}
                        c00={s}
                        c01={s + 1}
                        c02={s + 2}
                        c03={s + 3}
                        c04={s + 4}
                        c05={s + 5}
                        c06={s + 6}
                        c07={s + 7}
                        c08={s + 8}
                        c09={s + 9}
                        c10={s + 10}
                        c11={s + 11}
                        c12={s + 12}
                        c13={s + 13}
                        c14={s + 14}
                        c15={s + 15}
                        c16={s + 16}
                        c17={s + 17}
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
fn Group(group: u32, items: Vec<Item>, selected: u32) -> Element {
    let rows: Vec<Element> = items
        .iter()
        .map(|item| {
            rsx! {
                <Row
                    key={item.id}
                    id={item.id}
                    label={item.label.clone()}
                    score={item.score}
                    selected={item.id == selected}
                />
            }
        })
        .collect();

    rsx! {
        <tbody data-m="group">
            <tr><th>{group}</th></tr>
            {rows}
        </tbody>
    }
}

fn group_of(items: &[Item], group: u32) -> Vec<Item> {
    items
        .iter()
        .filter(|item| item.id % 5 == group)
        .cloned()
        .collect()
}

#[component(export)]
pub fn ListNested() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();

    let groups: Vec<Element> = items.with(|list| {
        (0..5_u32)
            .map(|group| {
                rsx! {
                    <Group
                        key={group}
                        group={group}
                        items={group_of(list, group)}
                        selected={current}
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
            <table>{groups}</table>
        </section>
    }
}
