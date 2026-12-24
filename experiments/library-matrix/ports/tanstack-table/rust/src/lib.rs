//! Entry of the Rust port: the seeded program of libraries/tanstack-table/reference.mjs. The input
//! is read through typed property getters; the result is a JS array of steps.

#![forbid(unsafe_code)]

#[macro_use]
extern crate alloc;

mod filter_fns;
mod row;
mod row_models;
mod sort_fns;
mod table;
mod value;

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use mires::collections::HashMap;
use mires::{js_bindings, js_export, JsArray, JsString, JsValue};

use crate::filter_fns::FilterValue;
use crate::row_models::{ColumnFilter, ColumnSort, Columns, Expanded, Pagination};
use crate::table::Table;
use crate::value::{AggregationFn, Column, FilterFn, SortFn, SortUndefined, Value};

js_bindings! {
    #[js(get = "seed")]
    fn input_seed(input: JsValue) -> i32;

    #[js(get = "salt")]
    fn input_salt(input: JsValue) -> i32;

    #[js(get = "rows")]
    fn input_rows(input: JsValue) -> usize;

    #[js(get = "pageSize")]
    fn input_page_size(input: JsValue) -> usize;

    #[js(get = "repeat")]
    fn input_repeat(input: JsValue) -> i32;

    #[js(get = "script")]
    fn input_script(input: JsValue) -> JsArray<JsString>;

    #[js(get = "detail")]
    fn input_detail(input: JsValue) -> bool;
}

/// mulberry32: a seeded generator of [0, 1).
struct Random(u32);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let s = self.0;
        let t = (s ^ (s >> 15)).wrapping_mul(1 | s);
        let t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        f64::from(t ^ (t >> 14)) / 4_294_967_296.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }

    fn pick<'a, T: ?Sized>(&mut self, items: &[&'a T]) -> &'a T {
        items[self.below(items.len())]
    }

    fn flip(&mut self) -> bool {
        self.below(2) == 1
    }
}

/// `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
fn mix_number(hash: i32, value: f64) -> i32 {
    let sum = (f64::from(hash.wrapping_mul(31)) + value).trunc();
    (sum - 4_294_967_296.0 * ((sum + 2_147_483_648.0) / 4_294_967_296.0).floor()) as i32
}

fn mix_text(mut hash: i32, text: &str) -> i32 {
    for byte in text.bytes() {
        hash = hash.wrapping_mul(31).wrapping_add(i32::from(byte));
    }
    hash
}

const FIRST_NAMES: [&str; 24] = [
    "Ada",
    "Alan",
    "Barbara",
    "Claude",
    "Dennis",
    "Donald",
    "Edsger",
    "Frances",
    "Grace",
    "Guido",
    "Hedy",
    "Jean",
    "John",
    "Karen",
    "Katherine",
    "Ken",
    "Leslie",
    "Linus",
    "Margaret",
    "Niklaus",
    "Radia",
    "Robin",
    "Shafi",
    "Tony",
];
const LAST_NAMES: [&str; 22] = [
    "Allen",
    "Backus",
    "Dijkstra",
    "Goldwasser",
    "Hamilton",
    "Hoare",
    "Hopper",
    "Johnson",
    "Kernighan",
    "Knuth",
    "Lamarr",
    "Lamport",
    "Liskov",
    "Lovelace",
    "Milner",
    "Perlman",
    "Ritchie",
    "Shannon",
    "Thompson",
    "Torvalds",
    "Turing",
    "Wirth",
];
const STATUSES: [&str; 3] = ["relationship", "complicated", "single"];
const REGIONS: [&str; 7] = [
    "north", "south", "east", "west", "central", "coast", "island",
];
const SEARCHES: [&str; 9] = ["an", "er", "th", "on", "li", "gr", "zz", "a1", "7"];
const GROUPINGS: [&[&str]; 4] = [
    &["status"],
    &["region"],
    &["region", "status"],
    &["status", "region", "firstName"],
];

fn columns() -> Columns {
    let column = |index, id, sort_fn, filter_fn, aggregation_fn, enable_global_filter| {
        Rc::new(Column {
            index,
            id,
            sort_fn,
            filter_fn,
            aggregation_fn,
            enable_global_filter,
            sort_undefined: SortUndefined::Last,
            invert_sorting: false,
        })
    };
    use {AggregationFn as A, FilterFn as F, SortFn as S};
    Rc::new(vec![
        column(
            0,
            "firstName",
            S::Text,
            F::IncludesString,
            A::UniqueCount,
            true,
        ),
        column(1, "lastName", S::Text, F::IncludesString, A::Count, true),
        column(2, "code", S::Alphanumeric, F::StartsWith, A::First, true),
        column(3, "age", S::Basic, F::InNumberRange, A::Mean, false),
        column(4, "visits", S::Basic, F::InNumberRange, A::Sum, false),
        column(5, "progress", S::Basic, F::InNumberRange, A::Median, false),
        column(6, "status", S::Text, F::EqualsString, A::Count, true),
        column(7, "region", S::Text, F::EqualsString, A::Max, true),
    ])
}

/// One value per column, in the order of `columns`.
fn make_person(random: &mut Random) -> Rc<Vec<Value>> {
    let text = |text: &str| Value::Text(Rc::from(text));
    let first_name = text(random.pick(&FIRST_NAMES));
    let last_name = text(random.pick(&LAST_NAMES));
    let letter = b"abcdefgh"[random.below(8)] as char;
    let code = format!("{letter}{}-{}", random.below(400), random.below(30));
    let age = if random.below(40) == 0 {
        Value::Undefined
    } else {
        Value::Number((18 + random.below(60)) as f64)
    };
    let visits = Value::Number(random.below(1000) as f64);
    let progress = Value::Number(random.below(10000) as f64 / 100.0);
    let status = text(random.pick(&STATUSES));
    let region = text(random.pick(&REGIONS));
    Rc::new(vec![
        first_name,
        last_name,
        text(&code),
        age,
        visits,
        progress,
        status,
        region,
    ])
}

fn filter_value(random: &mut Random, id: &str) -> FilterValue {
    let search = |text: &str| FilterValue::Search(String::from(text));
    match id {
        "firstName" => search(&random.pick(&FIRST_NAMES)[0..2]),
        "lastName" => search(&random.pick(&LAST_NAMES)[1..3]),
        "code" => {
            let letter = b"ABCDEFGH"[random.below(8)] as char;
            FilterValue::Search(format!("{letter}{}", 1 + random.below(9)))
        }
        "age" => {
            let low = 18 + random.below(40);
            let high = low + 5 + random.below(30);
            FilterValue::Range {
                min: low as f64,
                max: high as f64,
            }
        }
        "visits" => {
            let low = random.below(700) as f64;
            FilterValue::Range {
                min: low + 300.0,
                max: low,
            }
        }
        "progress" => {
            let low = random.below(60) as f64;
            FilterValue::Range {
                min: low + 0.5,
                max: low + 40.25,
            }
        }
        "status" => search(random.pick(&STATUSES)),
        _ => search(random.pick(&REGIONS)),
    }
}

struct Program {
    table: Table,
    columns: Columns,
    random: Random,
    page_size: usize,
    detail: bool,
    hash: i32,
    out: JsArray<JsValue>,
}

impl Program {
    fn column_id(&mut self) -> String {
        let index = self.random.below(self.columns.len());
        String::from(self.columns[index].id)
    }

    fn sort_by(&mut self, index: usize) -> ColumnSort {
        ColumnSort {
            id: String::from(self.columns[index].id),
            desc: self.random.flip(),
        }
    }

    fn act(&mut self, op: &str) {
        // Every change but paging returns to the first page, as a grid does.
        if op != "page" {
            self.table.set_pagination(Pagination {
                page_index: 0,
                page_size: self.page_size,
            });
        }
        match op {
            "sort" => {
                let index = self.random.below(self.columns.len());
                let sort = self.sort_by(index);
                self.table.set_sorting(vec![sort]);
            }
            "multisort" => {
                let first = self.random.below(8);
                let first_sort = self.sort_by(first);
                let second = (first + 1 + self.random.below(7)) % 8;
                let second_sort = self.sort_by(second);
                self.table.set_sorting(vec![first_sort, second_sort]);
            }
            "unsort" => self.table.set_sorting(Vec::new()),
            "filter" => {
                let id = self.column_id();
                let value = filter_value(&mut self.random, &id);
                self.table
                    .set_column_filters(|_| vec![ColumnFilter { id, value }]);
            }
            "narrow" => {
                let id = self.column_id();
                let value = filter_value(&mut self.random, &id);
                self.table.set_column_filters(|old| {
                    let mut next: Vec<_> = old
                        .iter()
                        .filter(|filter| filter.id != id)
                        .cloned()
                        .collect();
                    next.push(ColumnFilter { id, value });
                    next
                });
            }
            "unfilter" => self.table.set_column_filters(|_| Vec::new()),
            "search" => {
                let search = self.random.pick(&SEARCHES);
                self.table.set_global_filter(Some(search));
            }
            "unsearch" => self.table.set_global_filter(None),
            "group" => {
                let grouping = self.random.pick(&GROUPINGS);
                self.table
                    .set_grouping(grouping.iter().map(|&id| String::from(id)).collect());
            }
            "ungroup" => self.table.set_grouping(Vec::new()),
            "expand" => self.table.set_expanded(Expanded::All),
            "open" => {
                let model = self.table.sorted_row_model();
                let mut ids = HashMap::new();
                for row in model.rows.iter().take(5) {
                    ids.insert(row.id.clone(), true);
                }
                self.table.set_expanded(Expanded::Rows(ids));
            }
            "collapse" => self.table.set_expanded(Expanded::Rows(HashMap::new())),
            "page" => {
                let length = self.table.pre_paginated_row_model().rows.len();
                let pages = length.div_ceil(self.page_size).max(1);
                let page_index = self.random.below(pages);
                self.table.set_pagination(Pagination {
                    page_index,
                    page_size: self.page_size,
                });
            }
            _ => {}
        }
    }

    /// Reads every cell of the visible page, and reports on the step.
    fn render(&mut self, op: &str) {
        let model = self.table.row_model();
        let mut hash = self.hash;
        let mut cells: JsArray<JsValue> = JsArray::new();
        for row in model.rows.iter() {
            hash = mix_number(mix_text(hash, &row.id), row.depth.get() as f64);
            let mut line: JsArray<JsValue> = JsArray::new();
            line.push(JsValue::erase(row.id.as_str()));
            line.push(JsValue::erase(row.depth.get()));
            line.push(JsValue::erase(row.sub_rows.borrow().len()));
            for column in self.columns.iter() {
                let value = row.get_value(column);
                match value {
                    Value::Undefined => {}
                    Value::Text(text) => hash = mix_text(hash, text),
                    Value::Number(number) => hash = mix_number(hash, *number),
                }
                if self.detail {
                    line.push(match value {
                        Value::Undefined => JsValue::null(),
                        Value::Text(text) => JsValue::erase(&**text),
                        Value::Number(number) => JsValue::erase(*number),
                    });
                }
            }
            if self.detail {
                cells.push(line.as_value());
            }
        }
        self.hash = hash;

        let mut step: JsArray<JsValue> = JsArray::new();
        step.push(JsValue::erase(op));
        step.push(JsValue::erase(
            self.table.filtered_row_model().flat_rows.len(),
        ));
        step.push(JsValue::erase(self.table.grouped_row_model().rows.len()));
        step.push(JsValue::erase(
            self.table.pre_paginated_row_model().rows.len(),
        ));
        step.push(JsValue::erase(model.rows.len()));
        step.push(JsValue::erase(model.flat_rows.len()));
        step.push(JsValue::erase(hash));
        if self.detail {
            step.push(cells.as_value());
        }
        self.out.push(step.as_value());
    }
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let seed = input_seed(input);
    let mut people = Random(seed.wrapping_add(input_salt(input)) as u32);
    let mut data = Vec::new();
    for _ in 0..input_rows(input) {
        data.push(make_person(&mut people));
    }
    let page_size = input_page_size(input);
    let columns = columns();
    let mut program = Program {
        table: Table::new(
            data,
            Rc::clone(&columns),
            Pagination {
                page_index: 0,
                page_size,
            },
        ),
        columns,
        random: Random(seed as u32),
        page_size,
        detail: input_detail(input),
        hash: 0,
        out: JsArray::new(),
    };
    program.render("mount");
    let script = input_script(input);
    for _ in 0..input_repeat(input) {
        for index in 0..script.len() {
            let op = String::from(script.get(index));
            program.act(&op);
            program.render(&op);
        }
    }
    program.out.as_value()
}
