//! Values derived during render, each computed by a probed helper.

use mires::prelude::*;
use mires_react::prelude::*;

use crate::common::{edit_at, probe, rank, relabel_at, seed, Item, Row, N};

#[component(export)]
pub fn DerivedHelper() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (desk, set_desk) = use_state(|| 0_u32);
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current_desk = desk.get();
    let current = selected.get();
    let count = ticks.get();

    let top: Vec<Item> = items.with(|list| rank(list, current_desk));
    let rows: Vec<Element> = top
        .iter()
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
        .collect();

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

fn at_least(items: &[Item], floor: u32) -> Vec<Item> {
    probe("filter");
    items
        .iter()
        .filter(|item| item.score >= floor)
        .cloned()
        .collect()
}

fn ordered(items: &[Item], descending: bool) -> Vec<Item> {
    probe("order");
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| a.score.cmp(&b.score).then(a.id.cmp(&b.id)));
    if descending {
        sorted.reverse();
    }
    sorted
}

fn total(items: &[Item]) -> u32 {
    probe("sum");
    items.iter().map(|item| item.score).sum()
}

#[component(export)]
pub fn DerivedChain() -> Element {
    let (items, _set_items) = use_state(|| seed(N));
    let (floor, set_floor) = use_state(|| 0_u32);
    let (descending, set_descending) = use_state(|| false);
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current_floor = floor.get();
    let is_descending = descending.get();
    let current = selected.get();
    let count = ticks.get();

    let visible: Vec<Item> = items.with(|list| at_least(list, current_floor));
    let sorted: Vec<Item> = ordered(&visible, is_descending);
    let sum = total(&visible);
    let rows: Vec<Element> = sorted
        .iter()
        .take(30)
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
        .collect();

    rsx! {
        <section>
            <output>{count}</output>
            <output>{sum}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button data-act="select" on_click={move |_| set_selected.update(|s| (s + 11) % N)}>
                "select"
            </button>
            <button data-act="flip" on_click={move |_| set_descending.update(|v| !*v)}>
                "flip"
            </button>
            <button data-act="floor" on_click={move |_| set_floor.update(|f| (f + 10) % 60)}>
                "floor"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

fn use_ranked(items: State<Vec<Item>>) -> (Vec<Item>, StateSetter<u32>) {
    let (desk, set_desk) = use_state(|| 0_u32);
    let current_desk = desk.get();
    let top = items.with(|list| rank(list, current_desk));
    (top, set_desk)
}

#[component(export)]
pub fn DerivedCustomHook() -> Element {
    let (items, _set_items) = use_state(|| seed(N));
    let (selected, set_selected) = use_state(|| 0_u32);
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let current = selected.get();
    let count = ticks.get();
    let (top, set_desk) = use_ranked(items);

    let rows: Vec<Element> = top
        .iter()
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
        .collect();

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
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[derive(Clone, Debug)]
struct Board {
    items: Vec<Item>,
    desk: u32,
    ticks: u32,
}

#[component(export)]
pub fn DerivedStructState() -> Element {
    let (board, set_board) = use_state(|| Board {
        items: seed(N),
        desk: 0,
        ticks: 0,
    });
    let count = board.with(|b| b.ticks);

    let top: Vec<Item> = board.with(|b| rank(&b.items, b.desk));
    let rows: Vec<Element> = top
        .iter()
        .map(|item| {
            rsx! {
                <Row
                    key={item.id}
                    id={item.id}
                    label={item.label.clone()}
                    score={item.score}
                    selected={false}
                />
            }
        })
        .collect();

    rsx! {
        <section>
            <output>{count}</output>
            <button
                data-act="tick"
                on_click={move |_| {
                    set_board.update(|b| Board { ticks: b.ticks + 1, ..b.clone() });
                }}
            >
                "tick"
            </button>
            <button
                data-act="desk"
                on_click={move |_| {
                    set_board.update(|b| Board { desk: (b.desk + 1) % 5, ..b.clone() });
                }}
            >
                "desk"
            </button>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

#[js_export]
#[derive(Clone)]
pub struct Entry {
    pub id: u32,
    pub score: u32,
}

fn rank_entries(entries: &[Entry], desk: u32) -> Vec<Entry> {
    probe("rank");
    let mut top: Vec<Entry> = entries
        .iter()
        .filter(|entry| entry.id % 5 == desk)
        .cloned()
        .collect();
    top.sort_by(|a, b| b.score.cmp(&a.score).then(a.id.cmp(&b.id)));
    top.truncate(20);
    top
}

#[component(export)]
pub fn DerivedJsProp(data: Vec<Entry>, desk: u32, selected: u32) -> Element {
    let top = rank_entries(&data, desk);
    let rows: Vec<Element> = top
        .iter()
        .map(|entry| {
            rsx! {
                <Row
                    key={entry.id}
                    id={entry.id}
                    label={format!("entry {}", entry.id)}
                    score={entry.score}
                    selected={entry.id == selected}
                />
            }
        })
        .collect();

    rsx! {
        <section>
            <output>{desk}</output>
            <table><tbody>{rows}</tbody></table>
        </section>
    }
}

fn even_ids(items: &[Item]) -> Vec<u32> {
    probe("visible");
    items
        .iter()
        .filter(|item| item.score.is_multiple_of(2))
        .map(|item| item.id)
        .collect()
}

fn describe(ids: &[u32]) -> String {
    probe("describe");
    let sum: u32 = ids.iter().sum();
    format!("{} ids, sum {sum}", ids.len())
}

#[component(export)]
pub fn DerivedValueEqual() -> Element {
    let (items, set_items) = use_state(|| seed(N));
    let (ticks, set_ticks) = use_state(|| 0_u32);
    let count = ticks.get();

    let visible: Vec<u32> = items.with(|list| even_ids(list));
    let summary = describe(&visible);

    rsx! {
        <section>
            <output>{count}</output>
            <button data-act="tick" on_click={move |_| set_ticks.update(|n| n + 1)}>"tick"</button>
            <button
                data-act="relabel"
                on_click={move |_| set_items.update(|list| relabel_at(list, 3))}
            >
                "relabel"
            </button>
            <button
                data-act="rescore"
                on_click={move |_| set_items.update(|list| edit_at(list, 3))}
            >
                "rescore"
            </button>
            <p data-m="summary">{summary}</p>
        </section>
    }
}
