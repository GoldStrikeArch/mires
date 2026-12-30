//! Zod's record parser.

use std::cell::Cell;
use std::collections::HashSet;

use mires::JsValue;

use crate::host::{self, Text};
use crate::issue::{finalize_all, Details, Issue, PathKey, Payload};
use crate::memo::Context;
use crate::ordered::{Literal, LiteralSet};
use crate::schema::Schema;

pub fn parse(
    schema: &Schema,
    key: &Schema,
    value: &Schema,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let input = payload.value;
    if !host::is_plain_object(input) {
        return schema.invalid_type(payload, "record");
    }
    let values = key.values();
    payload.value = ctx.alloc(input, host::new_object());
    match values {
        Some(values) => listed_keys(schema, key, value, &values, input, payload, ctx),
        None => open_keys(schema, key, value, input, payload, ctx),
    }
}

thread_local!(static NUMERIC: Cell<JsValue> = Cell::new(host::regexp("^-?\\d+(?:\\.\\d+)?$", "")));

/// The key schema lists its keys, so each must be there and no other may.
fn listed_keys(
    schema: &Schema,
    key: &Schema,
    value: &Schema,
    values: &LiteralSet,
    input: JsValue,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let mut known = HashSet::new();
    for literal in values.keys() {
        let (name, path) = match literal {
            Literal::Text(text) => (text, PathKey::Name(text)),
            Literal::Number(bits) => (literal.plain(), PathKey::Number(f64::from_bits(bits))),
            _ => continue,
        };
        known.insert(name);
        if name == "__proto__" {
            continue;
        }
        let result = key.run(Payload::new(literal.value()), ctx);
        if result.issues.is_empty() {
            store(
                value,
                host::to_text(result.value),
                name,
                path,
                input,
                &mut payload,
                ctx,
            );
        } else {
            payload
                .issues
                .push(invalid_key(schema, result, path, literal.value()));
        }
    }
    let mut unrecognized = Vec::new();
    for name in host::elements(host::keys(input)).map(host::text) {
        if !known.contains(name) {
            unrecognized.push(name);
        }
    }
    if unrecognized.is_empty() {
        return payload;
    }
    payload.fail(
        Issue::new(
            Details::UnrecognizedKeys { keys: unrecognized },
            input,
            &schema.error,
        )
        .resuming(true),
    )
}

fn open_keys(
    schema: &Schema,
    key: &Schema,
    value: &Schema,
    input: JsValue,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let numeric = NUMERIC.get();
    for own in host::elements(host::own_keys(input)) {
        let name = host::text(own);
        if name == "__proto__" || !host::is_enumerable(input, name) {
            continue;
        }
        let mut result = key.run(Payload::new(own), ctx);
        if host::test(numeric, own) && !result.issues.is_empty() {
            let retry = key.run(Payload::new(host::to_number(own).into()), ctx);
            if retry.issues.is_empty() {
                result = retry;
            }
        }
        if result.issues.is_empty() {
            store(
                value,
                host::to_text(result.value),
                name,
                PathKey::Name(name),
                input,
                &mut payload,
                ctx,
            );
        } else {
            payload
                .issues
                .push(invalid_key(schema, result, PathKey::Name(name), own));
        }
    }
    payload
}

fn invalid_key(schema: &Schema, result: Payload, key: PathKey, input: JsValue) -> Issue {
    Issue::new(
        Details::InvalidKey {
            issues: finalize_all(result.issues),
        },
        input,
        &schema.error,
    )
    .at(vec![key])
}

/// Parses the value of `name` and stores it under the key the key schema gave.
fn store(
    value: &Schema,
    output_key: Text,
    name: Text,
    path: PathKey,
    input: JsValue,
    payload: &mut Payload,
    ctx: &mut Context,
) {
    if output_key == "__proto__" {
        return;
    }
    let result = value.run(Payload::new(host::get(input, name)), ctx);
    if !result.issues.is_empty() {
        payload.adopt(path, result.issues);
    }
    host::set(payload.value, output_key, result.value);
}
