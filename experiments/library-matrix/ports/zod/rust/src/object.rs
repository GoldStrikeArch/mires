//! Zod's interpreted object parser.

use mires::JsValue;

use crate::host::{self, Text};
use crate::issue::{Details, Issue, PathKey, Payload};
use crate::memo::Context;
use crate::schema::{Def, Object, OptIn, Schema};

pub fn parse(schema: &Schema, def: &Object, mut payload: Payload, ctx: &mut Context) -> Payload {
    let input = payload.value;
    if !host::is_object(input) {
        return schema.invalid_type(payload, "object");
    }
    payload.value = ctx.alloc(input, host::new_object());
    for (key, field) in &def.shape {
        if *key == "__proto__" {
            continue;
        }
        let (optin, optional_out) = (field.optin(), field.is_optional_out());
        let result = field.run(Payload::new(host::get(input, key)), ctx);
        handle_property(result, &mut payload, key, input, optin, optional_out);
    }
    match &def.catchall {
        Some(catchall) => handle_catchall(schema, def, catchall, input, payload, ctx),
        None => payload,
    }
}

fn handle_property(
    result: Payload,
    target: &mut Payload,
    key: Text,
    input: JsValue,
    optin: OptIn,
    optional_out: bool,
) {
    let present = host::has(input, key);
    if !present && optional_out && optin == OptIn::Optional {
        return;
    }
    let failed = !result.issues.is_empty();
    if failed {
        if optin != OptIn::Required && optional_out && !present {
            return;
        }
        target.adopt(PathKey::Name(key), result.issues);
    }
    if !present && optin == OptIn::Required {
        if !failed {
            let details = Details::InvalidType {
                expected: "nonoptional",
                received: None,
                format: None,
            };
            target.issues.push(
                Issue::new(details, JsValue::undefined(), &None).at(vec![PathKey::Name(key)]),
            );
        }
        return;
    }
    if !result.value.is_undefined() || present || (optin == OptIn::Defaulted && !optional_out) {
        host::set(target.value, key, result.value);
    }
}

fn handle_catchall(
    schema: &Schema,
    def: &Object,
    catchall: &Schema,
    input: JsValue,
    mut payload: Payload,
    ctx: &mut Context,
) -> Payload {
    let mut unrecognized = Vec::new();
    let known = def
        .key_set
        .get_or_init(|| def.shape.iter().map(|(key, _)| *key).collect());
    let strict = matches!(catchall.def, Def::Never);
    let (optin, optional_out) = (catchall.optin(), catchall.is_optional_out());
    for key in host::elements(host::keys(input)).map(host::text) {
        if known.contains(key) {
            continue;
        }
        if strict {
            unrecognized.push(key);
        } else if key != "__proto__" {
            let result = catchall.run(Payload::new(host::get(input, key)), ctx);
            handle_property(result, &mut payload, key, input, optin, optional_out);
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
