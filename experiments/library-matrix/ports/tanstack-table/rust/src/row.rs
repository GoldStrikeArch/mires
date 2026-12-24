//! Rows and `row.getValue`, with the aggregation functions that a group row's values need.
//!
//! A row is shared by every model that contains it, so it lives in an `Rc`, and the fields that the
//! row models write are cells. The caches are `OnceCell`s: a value is computed once and then
//! borrowed from its cache.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::{Cell, OnceCell, RefCell};

use mires::collections::HashSet;

use crate::value::{AggregationFn, Column, Value};

pub type Rows = Rc<Vec<Rc<Row>>>;

/// One empty slot per column.
fn slots<T>(column_count: usize) -> Vec<OnceCell<T>> {
    (0..column_count).map(|_| OnceCell::new()).collect()
}

/// Whether a row passes a filter.
#[derive(Clone, Copy, PartialEq)]
pub enum Mark {
    Untested,
    Passed,
    Failed,
}

/// The outcome of filtering a row.
pub struct Marks {
    /// One mark per column, and the global filter's in the last slot.
    pub filters: Vec<Mark>,
    #[expect(
        dead_code,
        reason = "allocated for each row as upstream; no filter stores meta data"
    )]
    meta: Vec<OnceCell<Value>>,
}

impl Marks {
    pub fn new(column_count: usize) -> Self {
        Marks {
            filters: (0..=column_count).map(|_| Mark::Untested).collect(),
            meta: slots(column_count),
        }
    }
}

/// The caches of a row. A copy of the row shares them.
pub struct Caches {
    values: Vec<OnceCell<Value>>,
    #[expect(
        dead_code,
        reason = "allocated for each row as upstream; only faceting reads it"
    )]
    unique_values: Vec<OnceCell<Vec<Value>>>,
    #[expect(
        dead_code,
        reason = "allocated for each row as upstream; no column has a grouping value"
    )]
    grouping_values: Vec<OnceCell<Value>>,
}

pub struct Row {
    pub id: String,
    pub index: usize,
    pub original: Rc<Vec<Value>>,
    pub depth: Cell<usize>,
    pub parent_id: RefCell<Option<Rc<str>>>,
    pub sub_rows: RefCell<Rows>,
    pub caches: Rc<Caches>,
    pub marks: RefCell<Rc<Marks>>,
    pub group: Option<Rc<Group>>,
}

impl Row {
    pub fn new(
        column_count: usize,
        id: String,
        original: Rc<Vec<Value>>,
        index: usize,
        depth: usize,
        parent_id: Option<Rc<str>>,
    ) -> Self {
        Row {
            id,
            index,
            original,
            depth: Cell::new(depth),
            parent_id: RefCell::new(parent_id),
            sub_rows: RefCell::new(Rc::new(Vec::new())),
            caches: Rc::new(Caches {
                values: slots(column_count),
                unique_values: slots(column_count),
                grouping_values: slots(column_count),
            }),
            marks: RefCell::new(Rc::new(Marks::new(column_count))),
            group: None,
        }
    }

    /// A copy with other sub-rows, which shares everything else.
    pub fn with_sub_rows(&self, sub_rows: Rows) -> Self {
        Row {
            id: self.id.clone(),
            index: self.index,
            original: Rc::clone(&self.original),
            depth: Cell::new(self.depth.get()),
            parent_id: RefCell::new(self.parent_id.borrow().clone()),
            sub_rows: RefCell::new(sub_rows),
            caches: Rc::clone(&self.caches),
            marks: RefCell::new(Rc::clone(&self.marks.borrow())),
            group: self.group.clone(),
        }
    }

    pub fn has_sub_rows(&self) -> bool {
        !self.sub_rows.borrow().is_empty()
    }

    pub fn get_value(&self, column: &Column) -> &Value {
        match &self.group {
            Some(group) => group.get_value(column),
            None => {
                let index = column.index;
                self.caches.values[index].get_or_init(|| self.original[index].clone())
            }
        }
    }
}

/// What makes a row a group. A sorted copy of the row shares it.
pub struct Group {
    pub grouping_column: Rc<Column>,
    #[expect(
        dead_code,
        reason = "part of a group row; the program does not read it"
    )]
    pub grouping_value: String,
    #[expect(
        dead_code,
        reason = "part of a group row; the built-in aggregations do not read it"
    )]
    pub leaf_rows: Rows,
    pub grouping: Rc<Vec<Rc<Column>>>,
    pub depth: usize,
    /// The rows of the group before the next level of grouping.
    pub rows: Rows,
    /// The sub-rows as grouped, not as sorted.
    pub sub_rows: Rows,
    /// The caches of the row.
    pub caches: Rc<Caches>,
    /// Allocated by the first aggregation.
    pub aggregation_values: OnceCell<Vec<OnceCell<Value>>>,
}

impl Group {
    fn get_value(&self, column: &Column) -> &Value {
        let index = column.index;
        let level = self
            .grouping
            .iter()
            .position(|grouped| grouped.index == index);
        match level {
            Some(level) if level <= self.depth => {
                self.caches.values[index].get_or_init(|| self.rows[0].get_value(column).clone())
            }
            _ => self
                .aggregation_values
                .get_or_init(|| slots(self.caches.values.len()))[index]
                .get_or_init(|| self.aggregate(column)),
        }
    }

    fn aggregate(&self, column: &Column) -> Value {
        let rows = &self.rows;
        match column.aggregation_fn {
            AggregationFn::Sum if self.can_merge(column) => sum(&self.sub_row_results(column)),
            AggregationFn::Sum => sum_rows(rows, column),
            AggregationFn::Mean => mean(rows, column),
            AggregationFn::Median => median_of_rows(rows, column),
            AggregationFn::Max if self.can_merge(column) => max(&self.sub_row_results(column)),
            AggregationFn::Max => max_of_rows(rows, column),
            AggregationFn::Count if self.can_merge(column) => sum(&self.sub_row_results(column)),
            AggregationFn::Count => Value::Number(rows.len() as f64),
            AggregationFn::UniqueCount => unique_count(rows, column),
            AggregationFn::First if self.can_merge(column) => {
                self.sub_row_results(column)[0].clone()
            }
            AggregationFn::First => rows
                .first()
                .map_or(Value::Undefined, |row| row.get_value(column).clone()),
        }
    }

    /// Whether the sub-rows are groups by another column, whose own results can be merged.
    fn can_merge(&self, column: &Column) -> bool {
        !self.sub_rows.is_empty()
            && self.sub_rows.iter().all(|row| match &row.group {
                Some(group) => group.grouping_column.index != column.index,
                None => false,
            })
    }

    fn sub_row_results(&self, column: &Column) -> Vec<&Value> {
        self.sub_rows
            .iter()
            .map(|row| row.get_value(column))
            .collect()
    }
}

fn sum(results: &[&Value]) -> Value {
    let mut sum = 0.0;
    for &value in results {
        if let Value::Number(number) = value {
            sum += number;
        }
    }
    Value::Number(sum)
}

fn sum_rows(rows: &[Rc<Row>], column: &Column) -> Value {
    let mut sum = 0.0;
    for row in rows {
        if let Value::Number(number) = row.get_value(column) {
            sum += number;
        }
    }
    Value::Number(sum)
}

fn mean(rows: &[Rc<Row>], column: &Column) -> Value {
    let mut count = 0;
    let mut sum = 0.0;
    for row in rows {
        let value = row.get_value(column);
        if value.is_undefined() {
            continue;
        }
        let number = value.to_number();
        if !number.is_nan() {
            count += 1;
            sum += number;
        }
    }
    if count > 0 {
        Value::Number(sum / f64::from(count))
    } else {
        Value::Undefined
    }
}

/// The larger of a running maximum and a value; only numbers count.
fn larger(max: Option<f64>, value: &Value) -> Option<f64> {
    match (value, max) {
        (Value::Number(number), Some(max)) if *number <= max => Some(max),
        (Value::Number(number), _) => Some(*number),
        _ => max,
    }
}

fn max(results: &[&Value]) -> Value {
    let mut max = None;
    for &value in results {
        max = larger(max, value);
    }
    max.map_or(Value::Undefined, Value::Number)
}

fn max_of_rows(rows: &[Rc<Row>], column: &Column) -> Value {
    let mut max = None;
    for row in rows {
        max = larger(max, row.get_value(column));
    }
    max.map_or(Value::Undefined, Value::Number)
}

/// Counts the distinct values. A set per type stands for the JS `Set` of mixed values.
fn unique_count(rows: &[Rc<Row>], column: &Column) -> Value {
    let mut texts: HashSet<&str> = HashSet::new();
    let mut numbers: HashSet<u64> = HashSet::new();
    let mut undefined = false;
    for row in rows {
        match row.get_value(column) {
            Value::Undefined => undefined = true,
            Value::Text(text) => {
                texts.insert(text);
            }
            // Adding zero makes -0 and 0 the same key.
            Value::Number(number) => {
                numbers.insert((number + 0.0).to_bits());
            }
        }
    }
    Value::Number((texts.len() + numbers.len() + usize::from(undefined)) as f64)
}

fn median_of_rows(rows: &[Rc<Row>], column: &Column) -> Value {
    let mut values = Vec::new();
    for row in rows {
        if let Value::Number(number) = row.get_value(column) {
            values.push(*number);
        }
    }
    if values.is_empty() {
        Value::Undefined
    } else {
        Value::Number(median(&mut values))
    }
}

/// The bounded quickselect.
fn median(values: &mut [f64]) -> f64 {
    let length = values.len();
    let mid = length / 2;
    let is_odd = length % 2 == 1;
    let mut left = 0;
    let mut right = length - 1;
    let mut budget = if values.iter().any(|value| value.is_nan()) {
        0
    } else {
        length * 8
    };
    while left < right {
        let width = right - left + 1;
        if budget < width {
            values.sort_by(f64::total_cmp);
            return if is_odd {
                values[mid]
            } else {
                (values[mid - 1] + values[mid]) / 2.0
            };
        }
        budget -= width;
        let pivot = values[(left + right) / 2];
        let mut i = left;
        // One past the original's `j`, which may become -1.
        let mut end = right + 1;
        while i < end {
            while values[i] < pivot {
                i += 1;
            }
            while values[end - 1] > pivot {
                end -= 1;
            }
            if i < end {
                values.swap(i, end - 1);
                i += 1;
                end -= 1;
            }
        }
        if mid < end {
            right = end - 1;
        } else if mid >= i {
            left = i;
        } else {
            break;
        }
    }
    if is_odd {
        return values[mid];
    }
    let mut lower = values[0];
    for &value in &values[1..mid] {
        if value > lower {
            lower = value;
        }
    }
    (lower + values[mid]) / 2.0
}
