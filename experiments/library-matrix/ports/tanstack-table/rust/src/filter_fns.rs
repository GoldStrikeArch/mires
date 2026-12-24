//! The built-in filter functions with their resolvers.

use alloc::rc::Rc;
use alloc::string::String;

use crate::row::{Mark, Row};
use crate::value::{Column, FilterFn, Value};

#[derive(Clone, PartialEq)]
pub enum FilterValue {
    Search(String),
    Range { min: f64, max: f64 },
}

impl FilterValue {
    /// Whether a filter with this value does nothing and is not kept in the state.
    pub fn auto_remove(&self) -> bool {
        match self {
            FilterValue::Search(text) => text.is_empty(),
            FilterValue::Range { .. } => false,
        }
    }
}

/// A filter whose value was normalised once, before any row is tested.
pub struct ResolvedFilter {
    pub column: Rc<Column>,
    filter_fn: FilterFn,
    value: FilterValue,
}

impl ResolvedFilter {
    pub fn new(column: Rc<Column>, filter_fn: FilterFn, value: &FilterValue) -> Self {
        let value = match value {
            FilterValue::Search(text) if filter_fn != FilterFn::InNumberRange => {
                FilterValue::Search(text.to_lowercase())
            }
            FilterValue::Range { min, max } if filter_fn == FilterFn::InNumberRange => {
                let min = if min.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    *min
                };
                let max = if max.is_nan() { f64::INFINITY } else { *max };
                if min > max {
                    FilterValue::Range { min: max, max: min }
                } else {
                    FilterValue::Range { min, max }
                }
            }
            value => value.clone(),
        };
        ResolvedFilter {
            column,
            filter_fn,
            value,
        }
    }

    pub fn mark(&self, row: &Row) -> Mark {
        if self.test(row) {
            Mark::Passed
        } else {
            Mark::Failed
        }
    }

    fn test(&self, row: &Row) -> bool {
        let value = row.get_value(&self.column);
        match &self.value {
            FilterValue::Range { min, max } => match value {
                Value::Number(number) => {
                    self.filter_fn == FilterFn::InNumberRange && number >= min && number <= max
                }
                _ => false,
            },
            FilterValue::Search(search) => {
                let text = match value {
                    Value::Undefined => return false,
                    Value::Text(text) => text.to_lowercase(),
                    Value::Number(_) => value.to_text(),
                };
                match self.filter_fn {
                    FilterFn::IncludesString => text.contains(search.as_str()),
                    FilterFn::StartsWith => text.starts_with(search.as_str()),
                    FilterFn::EqualsString => text == *search,
                    FilterFn::InNumberRange => false,
                }
            }
        }
    }
}
