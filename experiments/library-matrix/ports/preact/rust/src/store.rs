//! The table's state (libraries/preact/store.mjs).

use std::cell::Cell;
use std::rc::Rc;

use crate::random::Mulberry32;
use crate::shared::Shared;
use crate::vnode::Text;

pub struct Row {
    pub id: u32,
    pub label: Text,
}

pub type Rows = Vec<Shared<Row>>;

#[derive(Default)]
pub struct Table {
    pub rows: Rc<Rows>,
    pub selected: u32,
}

#[derive(Clone, Copy)]
pub enum Action {
    Create(usize),
    Append(usize),
    Update,
    Edit,
    Shuffle,
    Swap,
    Insert,
    Drop,
    Reverse,
    Clear,
    Remove(u32),
    Select(u32),
}

thread_local! {
    static RANDOM: Cell<Mulberry32> = const { Cell::new(Mulberry32::new(0)) };
    static NEXT_ID: Cell<u32> = const { Cell::new(1) };
}

pub fn seed(value: i32, first_id: u32) {
    RANDOM.set(Mulberry32::new(value));
    NEXT_ID.set(first_id);
}

fn random(max: usize) -> usize {
    let mut generator = RANDOM.get();
    let value = generator.below(max);
    RANDOM.set(generator);
    value
}

const ADJECTIVES: [&str; 26] = [
    "pretty",
    "large",
    "big",
    "small",
    "tall",
    "short",
    "long",
    "handsome",
    "plain",
    "quaint",
    "clean",
    "elegant",
    "easy",
    "angry",
    "crazy",
    "helpful",
    "mushy",
    "odd",
    "unsightly",
    "adorable",
    "important",
    "inexpensive",
    "cheap",
    "expensive",
    "fancy",
    "naïve",
];
const COLOURS: [&str; 12] = [
    "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black",
    "orange", "紫色",
];
const NOUNS: [&str; 14] = [
    "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger",
    "pizza", "mouse", "keyboard", "🦊",
];

fn label() -> Text {
    let adjective = ADJECTIVES[random(ADJECTIVES.len())];
    let colour = COLOURS[random(COLOURS.len())];
    let noun = NOUNS[random(NOUNS.len())];
    format!("{adjective} {colour} {noun}").into()
}

fn create_row() -> Shared<Row> {
    let id = NEXT_ID.replace(NEXT_ID.get() + 1);
    Shared::new(Row { id, label: label() })
}

pub fn shuffled<T: Clone>(items: &[T]) -> Vec<T> {
    let mut out = items.to_vec();
    for index in (1..out.len()).rev() {
        out.swap(index, random(index + 1));
    }
    out
}

pub fn sample<T: Clone>(items: &[T], least: usize) -> Vec<T> {
    let mut out = shuffled(items);
    out.truncate(least + random(items.len() - least + 1));
    out
}

fn edit_tenth(rows: &[Shared<Row>]) -> Rows {
    let mut out = rows.to_vec();
    for _ in 0..rows.len().div_ceil(10) {
        let index = random(rows.len());
        out[index] = Shared::new(Row {
            id: rows[index].id,
            label: label(),
        });
    }
    out
}

fn swapped(rows: &[Shared<Row>]) -> Rows {
    let mut out = rows.to_vec();
    if rows.len() > 1 {
        let first = random(rows.len());
        out.swap(first, random(rows.len()));
    }
    out
}

fn inserted(rows: &[Shared<Row>]) -> Rows {
    let mut out = Vec::new();
    for row in rows {
        if random(10) == 0 {
            out.push(create_row());
        }
        out.push(row.clone());
    }
    out.push(create_row());
    out
}

fn updated(rows: &[Shared<Row>]) -> Rows {
    let update = |(index, row): (usize, &Shared<Row>)| {
        if index % 10 == 0 {
            Shared::new(Row {
                id: row.id,
                label: format!("{} !!!", &*row.label).into(),
            })
        } else {
            row.clone()
        }
    };
    rows.iter().enumerate().map(update).collect()
}

pub fn reduce(table: &Shared<Table>, action: Action) -> Shared<Table> {
    let Table { rows, selected } = &**table;
    let created = |count| (0..count).map(|_| create_row());
    let (rows, selected) = match action {
        Action::Create(count) => (created(count).collect(), 0),
        Action::Append(count) => (
            rows.iter().cloned().chain(created(count)).collect(),
            *selected,
        ),
        Action::Update => (updated(rows), *selected),
        Action::Edit => (edit_tenth(rows), *selected),
        Action::Shuffle => (shuffled(rows), *selected),
        Action::Swap => (swapped(rows), *selected),
        Action::Insert => (inserted(rows), *selected),
        Action::Drop => (
            rows.iter().filter(|_| random(10) != 0).cloned().collect(),
            *selected,
        ),
        Action::Reverse => (rows.iter().rev().cloned().collect(), *selected),
        Action::Clear => (Rows::new(), 0),
        Action::Remove(id) => (
            rows.iter().filter(|row| row.id != id).cloned().collect(),
            *selected,
        ),
        Action::Select(id) => {
            return Shared::new(Table {
                rows: rows.clone(),
                selected: id,
            })
        }
    };
    Shared::new(Table {
        rows: Rc::new(rows),
        selected,
    })
}
