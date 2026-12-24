//! Cell values and the columns that describe them.

use alloc::rc::Rc;
use alloc::string::{String, ToString};

/// The value of a cell.
#[derive(Clone)]
pub enum Value {
    Undefined,
    Text(Rc<str>),
    Number(f64),
}

impl Value {
    pub fn is_undefined(&self) -> bool {
        matches!(self, Value::Undefined)
    }

    /// `String(value)`
    pub fn to_text(&self) -> String {
        match self {
            Value::Undefined => String::from("undefined"),
            Value::Text(text) => String::from(&**text),
            Value::Number(number) => number.to_string(),
        }
    }

    /// `Number(value)`, NaN for a value that is not a number.
    pub fn to_number(&self) -> f64 {
        match self {
            Value::Undefined => f64::NAN,
            Value::Text(text) => text.parse().unwrap_or(f64::NAN),
            Value::Number(number) => *number,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum SortFn {
    Text,
    Alphanumeric,
    Basic,
}

#[derive(Clone, Copy, PartialEq)]
pub enum FilterFn {
    IncludesString,
    StartsWith,
    EqualsString,
    InNumberRange,
}

#[derive(Clone, Copy, PartialEq)]
pub enum AggregationFn {
    Sum,
    Mean,
    Median,
    Max,
    Count,
    UniqueCount,
    First,
}

/// Where a row with an undefined value sorts, in ascending order.
#[derive(Clone, Copy, PartialEq)]
pub enum SortUndefined {
    /// It is left to the sorting function.
    #[expect(dead_code, reason = "a column option that this program does not use")]
    BySortFn,
    Last,
}

/// A column definition. `index` is its slot in the data rows and in the caches.
pub struct Column {
    pub index: usize,
    pub id: &'static str,
    pub sort_fn: SortFn,
    pub filter_fn: FilterFn,
    pub aggregation_fn: AggregationFn,
    pub enable_global_filter: bool,
    pub sort_undefined: SortUndefined,
    pub invert_sorting: bool,
}
