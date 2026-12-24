//! The built-in sorting functions, in ascending order.

use alloc::string::String;
use core::cmp::Ordering;

use crate::row::Row;
use crate::value::{Column, SortFn, Value};

fn compare_numbers(a: f64, b: f64) -> Ordering {
    if a == b {
        Ordering::Equal
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Less
    }
}

fn compare_basic(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => compare_numbers(*a, *b),
        (Value::Text(a), Value::Text(b)) => (**a).cmp(&**b),
        (Value::Undefined, Value::Undefined) => Ordering::Equal,
        _ => Ordering::Less,
    }
}

/// The text to sort a value by, empty for a value that is neither a text nor a finite number.
fn sortable_text(value: &Value) -> String {
    match value {
        Value::Undefined => String::new(),
        Value::Number(number) if !number.is_finite() => String::new(),
        value => value.to_text(),
    }
}

/// The lower-case text to sort a value by.
fn lowercase(value: &Value) -> String {
    match value {
        Value::Text(text) => text.to_lowercase(),
        value => sortable_text(value),
    }
}

fn count_remaining_chunks(text: &[u8], index: usize) -> i32 {
    if index >= text.len() {
        return 0;
    }
    let (mut count, mut was_digit, start) = if index > 0 {
        (0, text[index - 1].is_ascii_digit(), index)
    } else {
        // The first character always starts a chunk.
        (1, text[0].is_ascii_digit(), 1)
    };
    for byte in &text[start..] {
        let digit = byte.is_ascii_digit();
        if digit != was_digit {
            count += 1;
        } else if count == 0 {
            return 1;
        }
        was_digit = digit;
    }
    count
}

/// Reads a run of digits and returns its end.
fn scan_digits(text: &str, bytes: &[u8], start: usize) -> (f64, usize) {
    let mut number = 0.0;
    let mut end = start;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        number = number * 10.0 + f64::from(bytes[end] - b'0');
        end += 1;
    }
    if number >= 1e15 {
        number = text[start..end].parse().unwrap_or(f64::INFINITY);
    }
    (number, end)
}

/// Compares runs of digits as numbers and the other characters one by one.
fn compare_chunks(a: &str, b: &str, ignore_case: bool) -> Ordering {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let mut ai = 0;
    let mut bi = 0;
    while ai < a_bytes.len() && bi < b_bytes.len() {
        let mut ac = a_bytes[ai];
        let mut bc = b_bytes[bi];
        if !ac.is_ascii_digit() {
            if ac != bc {
                if bc.is_ascii_digit() {
                    return if ai > 0 {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                }
                if ignore_case {
                    if ac > 127 || bc > 127 {
                        return compare_chunks(&a.to_lowercase(), &b.to_lowercase(), false);
                    }
                    ac = ac.to_ascii_lowercase();
                    bc = bc.to_ascii_lowercase();
                }
                if ac != bc {
                    return ac.cmp(&bc);
                }
            }
            ai += 1;
            bi += 1;
            continue;
        }
        if !bc.is_ascii_digit() {
            return if ai > 0 {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let (a_number, a_end) = scan_digits(a, a_bytes, ai);
        let (b_number, b_end) = scan_digits(b, b_bytes, bi);
        if a_number != b_number {
            return compare_numbers(a_number, b_number);
        }
        ai = a_end;
        bi = b_end;
    }
    count_remaining_chunks(a_bytes, ai).cmp(&count_remaining_chunks(b_bytes, bi))
}

fn is_safe_index(number: f64) -> bool {
    number >= 0.0 && number <= 9_007_199_254_740_991.0 && number == number.trunc()
}

fn compare_alphanumeric(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) if is_safe_index(*a) && is_safe_index(*b) => {
            compare_numbers(*a, *b)
        }
        (Value::Text(a), Value::Text(b)) => compare_chunks(a, b, true),
        _ => compare_chunks(&sortable_text(a), &sortable_text(b), true),
    }
}

/// Compares two rows by a column with the column's sorting function.
pub fn compare(row_a: &Row, row_b: &Row, column: &Column) -> Ordering {
    let a = row_a.get_value(column);
    let b = row_b.get_value(column);
    match column.sort_fn {
        SortFn::Text => lowercase(a).cmp(&lowercase(b)),
        SortFn::Alphanumeric => compare_alphanumeric(a, b),
        SortFn::Basic => compare_basic(a, b),
    }
}
