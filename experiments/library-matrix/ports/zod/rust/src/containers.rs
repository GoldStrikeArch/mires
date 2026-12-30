//! Arrays, tuples and intersections.

use mires::JsValue;

use crate::host;
use crate::issue::{Bound, Details, Issue, PathKey, Payload};
use crate::memo::Context;
use crate::merge::merge_intersection;
use crate::schema::{OptIn, Schema, SchemaRef};

pub fn array(
    schema: &Schema,
    element: &Schema,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let input = payload.value;
    if cap_size(schema, &mut payload) {
        return payload;
    }
    if !host::is_array(input) {
        return schema.invalid_type(payload, "array");
    }
    payload.value = ctx.alloc(input, host::new_array(host::length(input)));
    for index in 0..host::length(input) {
        let result = element.run(Payload::new(host::at(input, index)), ctx);
        store_item(result, &mut payload, index);
    }
    payload
}

/// Zod's `capSize`: an oversized array fails its size check before any element is parsed.
fn cap_size(schema: &Schema, payload: &mut Payload) -> bool {
    let caps = || {
        schema
            .checks
            .iter()
            .map_while(|check| check.size_cap().map(|cap| (cap, check)))
    };
    let Some(smallest) = caps().filter_map(|(cap, _)| cap).reduce(f64::min) else {
        return false;
    };
    let length = if host::is_array(payload.value) {
        host::length(payload.value) as f64
    } else {
        -1.0
    };
    if length <= smallest {
        return false;
    }
    let Some((_, check)) = caps().find(|(cap, _)| cap.is_some_and(|cap| length > cap)) else {
        return false;
    };
    let start = payload.issues.len();
    check.run(payload);
    payload.issues[start].resume = Some(false);
    payload.attach_schema(start, &schema.error);
    true
}

fn store_item(result: Payload, target: &mut Payload, index: usize) {
    if !result.issues.is_empty() {
        target.adopt(PathKey::Number(index as f64), result.issues);
    }
    host::set_at(target.value, index, result.value);
}

pub fn tuple(
    schema: &Schema,
    items: &[SchemaRef],
    rest: Option<&Schema>,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let input = payload.value;
    if !host::is_array(input) {
        return schema.invalid_type(payload, "tuple");
    }
    payload.value = ctx.alloc(input, host::new_array(0));
    let length = host::length(input);
    let optin_start = optional_start(items, |item| item.optin() != OptIn::Required);
    let optout_start = optional_start(items, Schema::is_optional_out);
    if rest.is_none() {
        let bound = |limit: usize| Bound {
            origin: "array",
            limit: limit as f64,
            inclusive: true,
            exact: false,
            note: None,
        };
        if length < optin_start {
            return payload.fail(Issue::new(
                Details::TooSmall(bound(optin_start)),
                input,
                &schema.error,
            ));
        }
        if length > items.len() {
            payload.issues.push(Issue::new(
                Details::TooBig(bound(items.len())),
                input,
                &schema.error,
            ));
        }
    }
    let results: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(index, item)| item.run(Payload::new(host::at(input, index)), ctx))
        .collect();
    if let Some(rest) = rest {
        for (offset, value) in host::elements(host::slice_from(input, items.len())).enumerate() {
            let result = rest.run(Payload::new(value), ctx);
            store_item(result, &mut payload, items.len() + offset);
        }
    }
    finish_tuple(results, payload, items, length, optout_start)
}

/// The first index from which every item may be absent.
fn optional_start(items: &[SchemaRef], omittable: impl Fn(&Schema) -> bool) -> usize {
    items
        .iter()
        .rposition(|item| !omittable(item))
        .map_or(0, |index| index + 1)
}

/// Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled.
fn finish_tuple(
    results: Vec<Payload>,
    mut payload: Payload,
    items: &[SchemaRef],
    length: usize,
    optout_start: usize,
) -> Payload {
    let output = payload.value;
    for (index, result) in results.into_iter().enumerate() {
        let absent_tail = index >= length && index >= optout_start;
        if absent_tail && (items[index].optin() == OptIn::Optional || !result.issues.is_empty()) {
            host::set_length(output, index);
            break;
        }
        store_item(result, &mut payload, index);
    }
    for index in (length..host::length(output)).rev() {
        if !items[index].is_optional_out() || !host::at(output, index).is_undefined() {
            break;
        }
        host::set_length(output, index);
    }
    payload
}

pub fn intersection(left: &Schema, right: &Schema, payload: Payload, ctx: &mut Context) -> Payload {
    let input: JsValue = payload.value;
    let left = left.run(Payload::new(input), ctx);
    let right = right.run(Payload::new(input), ctx);
    merge_intersection(payload, left, right)
}
