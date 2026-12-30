//! Zod's English locale.

use mires::JsValue;

use crate::host::{self, Text};
use crate::issue::{Bound, Details, Format, Issue};
use crate::ordered::Literal;

pub fn english(issue: &Issue) -> String {
    match &issue.details {
        Details::InvalidType { expected, .. } => {
            format!(
                "Invalid input: expected {expected}, received {}",
                received(issue.input)
            )
        }
        Details::InvalidValue { values } => match &values[..] {
            [only] => format!("Invalid input: expected {}", quoted(only)),
            _ => format!("Invalid option: expected one of {}", joined(values, "|")),
        },
        Details::TooBig(bound) => format!("Too big: expected {}", size(bound, "<")),
        Details::TooSmall(bound) => format!("Too small: expected {}", size(bound, ">")),
        Details::InvalidFormat(format) => match format {
            Format::Named { label, .. } => format!("Invalid {label}"),
            Format::Regex { pattern } => format!("Invalid string: must match pattern {pattern}"),
            Format::Includes(part) => format!("Invalid string: must include \"{part}\""),
            Format::StartsWith(prefix) => format!("Invalid string: must start with \"{prefix}\""),
            Format::EndsWith(suffix) => format!("Invalid string: must end with \"{suffix}\""),
        },
        Details::NotMultipleOf { divisor } => {
            format!(
                "Invalid number: must be a multiple of {}",
                host::number_text(*divisor)
            )
        }
        Details::UnrecognizedKeys { keys } => {
            let keys: Vec<_> = keys.iter().map(|key| Literal::Text(key)).collect();
            format!(
                "Unrecognized key{}: {}",
                if keys.len() > 1 { "s" } else { "" },
                joined(&keys, ", ")
            )
        }
        Details::InvalidKey { .. } => "Invalid key in record".to_owned(),
        Details::NoMatchingDiscriminator { options, .. } if !options.is_empty() => {
            let options: Vec<_> = options
                .iter()
                .map(|option| format!("'{}'", option.plain()))
                .collect();
            format!(
                "Invalid discriminator value. Expected {}",
                options.join(" | ")
            )
        }
        Details::NoMatchingDiscriminator { .. }
        | Details::InvalidUnion { .. }
        | Details::Custom => "Invalid input".to_owned(),
    }
}

fn size(bound: &Bound, sign: &str) -> String {
    let adjective = match bound {
        Bound { exact: true, .. } => "exactly ".to_owned(),
        Bound {
            inclusive: true, ..
        } => format!("{sign}="),
        _ => sign.to_owned(),
    };
    let limit = host::number_text(bound.limit);
    match bound.origin {
        "string" => format!("string to have {adjective}{limit} characters"),
        "array" => format!("array to have {adjective}{limit} items"),
        origin => format!("{origin} to be {adjective}{limit}"),
    }
}

/// Zod's `stringifyPrimitive`.
fn quoted(value: &Literal) -> String {
    match value {
        Literal::Text(text) => format!("\"{text}\""),
        other => other.plain().to_owned(),
    }
}

fn joined(values: &[Literal], separator: &str) -> String {
    values
        .iter()
        .map(quoted)
        .collect::<Vec<_>>()
        .join(separator)
}

/// Zod's `parsedType`, with the locale's names for the numbers that are not finite.
fn received(input: JsValue) -> Text {
    if input.is_number() {
        let number = host::number(input);
        return if number.is_finite() {
            "number"
        } else {
            host::number_text(number)
        };
    }
    if input.is_string() {
        return "string";
    }
    if input.is_boolean() {
        return "boolean";
    }
    if input.is_undefined() {
        return "undefined";
    }
    if input.is_null() {
        return "null";
    }
    if input.is_function() {
        return "function";
    }
    if host::is_array(input) {
        return "array";
    }
    let plain = host::prototype_of(host::new_object());
    if !host::prototype_of(input).strictly_equals(plain) && host::has(input, "constructor") {
        let constructor = host::get(input, "constructor");
        if constructor.is_truthy() {
            return host::text(host::get(constructor, "name"));
        }
    }
    "object"
}
