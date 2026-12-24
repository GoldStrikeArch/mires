//! The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
//! `react-hooks` entry (libraries/js-framework/reference.mjs).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

pub struct Mulberry32 {
    state: u32,
}

impl Mulberry32 {
    pub const fn new(seed: i32) -> Self {
        Self { state: seed as u32 }
    }

    pub fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x6d2b_79f5);
        let s = self.state;
        let mut t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }
}

thread_local! {
    static NEXT: RefCell<Mulberry32> = const { RefCell::new(Mulberry32::new(0)) };
    static NEXT_ID: Cell<i32> = const { Cell::new(1) };
    static ROWS: Cell<usize> = const { Cell::new(1000) };
}

/// Starts a run: every call seeds the generator, the first id and the table size again.
pub fn reset(seed: i32, first_id: i32, rows: usize) {
    NEXT.with(|next| *next.borrow_mut() = Mulberry32::new(seed));
    NEXT_ID.with(|id| id.set(first_id));
    ROWS.with(|count| count.set(rows));
}

fn random(max: usize) -> usize {
    (NEXT.with(|next| next.borrow_mut().next()) * 1000.0).round() as usize % max
}

const ADJECTIVES: [&str; 25] = [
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
];
const COLOURS: [&str; 11] = [
    "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black",
    "orange",
];
const NOUNS: [&str; 13] = [
    "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger",
    "pizza", "mouse", "keyboard",
];

pub struct RowData {
    pub id: i32,
    pub label: String,
}

/// Rows and the row list are shared handles: an unchanged row keeps its identity.
pub type Rows = Rc<Vec<Rc<RowData>>>;

pub struct State {
    pub data: Rows,
    pub selected: i32,
}

pub enum Action {
    Run,
    RunLots,
    Add,
    Update,
    Clear,
    SwapRows,
    Remove(i32),
    Select(i32),
}

fn build_data(count: usize) -> Vec<Rc<RowData>> {
    (0..count)
        .map(|_| {
            let id = NEXT_ID.with(|next| next.replace(next.get() + 1));
            let adjective = ADJECTIVES[random(ADJECTIVES.len())];
            let colour = COLOURS[random(COLOURS.len())];
            let noun = NOUNS[random(NOUNS.len())];
            Rc::new(RowData {
                id,
                label: format!("{adjective} {colour} {noun}"),
            })
        })
        .collect()
}

pub fn initial_state() -> State {
    State {
        data: Rc::new(Vec::new()),
        selected: 0,
    }
}

pub fn reducer(state: &State, action: &Action) -> State {
    let State { data, selected } = state;
    let selected = *selected;
    let rows = ROWS.with(Cell::get);
    match action {
        Action::Run => State {
            data: Rc::new(build_data(rows)),
            selected: 0,
        },
        Action::RunLots => State {
            data: Rc::new(build_data(rows * 10)),
            selected: 0,
        },
        Action::Add => State {
            data: Rc::new([data.as_slice(), &build_data(rows)].concat()),
            selected,
        },
        Action::Update => {
            let mut new_data = data.to_vec();
            for row in new_data.iter_mut().step_by(10) {
                *row = Rc::new(RowData {
                    id: row.id,
                    label: format!("{} !!!", row.label),
                });
            }
            State {
                data: Rc::new(new_data),
                selected,
            }
        }
        Action::Clear => State {
            data: Rc::new(Vec::new()),
            selected: 0,
        },
        Action::SwapRows => {
            let mut new_data = data.to_vec();
            if data.len() > rows - 2 {
                new_data.swap(1, rows - 2);
            }
            State {
                data: Rc::new(new_data),
                selected,
            }
        }
        Action::Remove(id) => {
            let index = data
                .iter()
                .position(|row| row.id == *id)
                .expect("the row is in the table");
            State {
                data: Rc::new([&data[..index], &data[index + 1..]].concat()),
                selected,
            }
        }
        Action::Select(id) => State {
            data: Rc::clone(data),
            selected: *id,
        },
    }
}
