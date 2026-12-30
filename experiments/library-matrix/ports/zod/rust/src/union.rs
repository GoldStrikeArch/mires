//! Unions, plain and discriminated.

use crate::host;
use crate::issue::{finalize_all, Details, Issue, PathKey, Payload};
use crate::memo::Context;
use crate::ordered::{Literal, OrderMap};
use crate::schema::{DiscriminatedUnion, Schema, SchemaRef};

pub fn parse(
    schema: &Schema,
    options: &[SchemaRef],
    payload: Payload,
    ctx: &mut Context,
) -> Payload {
    if let [only] = options {
        return only.run(payload, ctx);
    }
    let mut results = Vec::new();
    for option in options {
        let result = option.run(Payload::new(payload.value), ctx);
        if result.issues.is_empty() {
            return result;
        }
        results.push(result);
    }
    handle_results(schema, results, payload)
}

/// No option matched. One that only failed checks which do not abort still gives the result.
fn handle_results(schema: &Schema, mut results: Vec<Payload>, payload: Payload) -> Payload {
    let unaborted: Vec<_> = (0..results.len())
        .filter(|&index| !results[index].is_aborted(0))
        .collect();
    if let [only] = unaborted[..] {
        return results.swap_remove(only);
    }
    let errors = results
        .into_iter()
        .map(|result| finalize_all(result.issues))
        .collect();
    let issue = Issue::new(
        Details::InvalidUnion { errors },
        payload.value,
        &schema.error,
    );
    payload.fail(issue)
}

pub fn parse_discriminated(
    schema: &Schema,
    def: &DiscriminatedUnion,
    payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let input = payload.value;
    if !host::is_object(input) {
        return schema.invalid_type(payload, "object");
    }
    let by_value = def.by_value.get_or_init(|| options_by_value(def));
    let value = Literal::read(host::get(input, def.discriminator));
    if let Some(Some(option)) = value.and_then(|value| by_value.get(value)) {
        return option.run(payload, ctx);
    }
    let options = by_value
        .iter()
        .filter(|(_, option)| option.is_some())
        .map(|(value, _)| value)
        .collect();
    let details = Details::NoMatchingDiscriminator {
        discriminator: def.discriminator,
        options,
    };
    payload
        .fail(Issue::new(details, input, &schema.error).at(vec![PathKey::Name(def.discriminator)]))
}

/// Zod's `discriminatorMap`.
fn options_by_value(def: &DiscriminatedUnion) -> OrderMap<Literal, Option<SchemaRef>> {
    let mut map = OrderMap::new();
    for (index, option) in def.options.iter().enumerate() {
        let props = option.prop_values();
        let values = props
            .as_ref()
            .and_then(|props| props.get(def.discriminator))
            .filter(|values| values.keys().next().is_some());
        let Some(values) = values else {
            panic!("Invalid discriminated union option at index \"{index}\"");
        };
        for value in values.keys() {
            if map.contains(value) {
                assert!(
                    value == Literal::Undefined,
                    "Duplicate discriminator value \"{}\"",
                    value.plain()
                );
                *map.entry(value, || None) = None;
            } else {
                map.entry(value, || Some(option.clone()));
            }
        }
    }
    map
}
