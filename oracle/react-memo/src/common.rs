use mires::js_bindings;
use mires_react::prelude::*;

pub const N: u32 = 200;

js_bindings! {
    #[js(call = "__memoProbe", global)]
    fn memo_probe(name: &str);
}

/// Reports one execution of a derived computation to the runner. Called from plain helper
/// functions only, never from a component body, so it measures skipped work without changing
/// what either toolchain may memoize.
pub fn probe(name: &str) {
    memo_probe(name);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: u32,
    pub label: String,
    pub score: u32,
}

pub fn seed(count: u32) -> Vec<Item> {
    (0..count)
        .map(|id| Item {
            id,
            label: format!("item {id}"),
            score: (id * 37) % 101,
        })
        .collect()
}

pub fn edit_at(items: &[Item], index: usize) -> Vec<Item> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if i == index {
                Item {
                    id: item.id,
                    label: format!("{}!", item.label),
                    score: item.score + 1,
                }
            } else {
                item.clone()
            }
        })
        .collect()
}

pub fn relabel_at(items: &[Item], index: usize) -> Vec<Item> {
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            if i == index {
                Item {
                    id: item.id,
                    label: format!("{}?", item.label),
                    score: item.score,
                }
            } else {
                item.clone()
            }
        })
        .collect()
}

pub fn swap_ends(items: &[Item]) -> Vec<Item> {
    let mut next = items.to_vec();
    let last = next.len().saturating_sub(2);
    if last > 1 {
        next.swap(1, last);
    }
    next
}

pub fn remove_at(items: &[Item], index: usize) -> Vec<Item> {
    items
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, item)| item.clone())
        .collect()
}

pub fn bump(items: &[Item], id: u32, by: u32) -> Vec<Item> {
    items
        .iter()
        .map(|item| {
            if item.id == id {
                Item {
                    id: item.id,
                    label: item.label.clone(),
                    score: item.score + by,
                }
            } else {
                item.clone()
            }
        })
        .collect()
}

pub fn rank(items: &[Item], desk: u32) -> Vec<Item> {
    probe("rank");
    let mut top: Vec<Item> = items
        .iter()
        .filter(|item| item.id % 5 == desk)
        .cloned()
        .collect();
    top.sort_by(|a, b| b.score.cmp(&a.score).then(a.id.cmp(&b.id)));
    top.truncate(20);
    top
}

#[component]
pub fn Row(id: u32, label: String, score: u32, selected: bool) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{label}</td>
            <td>{score}</td>
        </tr>
    }
}

#[component]
pub fn ActionRow(
    id: u32,
    label: String,
    score: u32,
    selected: bool,
    on_bump: Callback<u32>,
) -> Element {
    rsx! {
        <tr data-m="row" class={if selected { "sel" } else { "" }}>
            <td>{id}</td>
            <td>{label}</td>
            <td>{score}</td>
            <td>
                <button data-act={format!("bump-{id}")} on_click={move |_| on_bump.emit(id)}>
                    "+"
                </button>
            </td>
        </tr>
    }
}

#[component]
pub fn Panel(name: String, value: u32) -> Element {
    rsx! {
        <div data-m="panel">
            <h3>{name}</h3>
            <p>{value}</p>
            <p>{value * 2}</p>
        </div>
    }
}
