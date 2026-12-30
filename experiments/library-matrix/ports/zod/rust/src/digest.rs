//! The hashes of the output, and the full results for `detail`.

use mires::{JsString, JsValue};

use crate::host::{self, Text};
use crate::issue::{Bound, Details, Format, PathKey, ZodIssue};

pub fn mix(hash: i32, word: i32) -> i32 {
    (hash ^ word).wrapping_mul(16_777_619)
}

fn mix_text(hash: i32, text: impl Into<JsString>) -> i32 {
    let text = text.into();
    let units = text.len();
    let sampled = [0, units >> 1, units.wrapping_sub(1)];
    sampled
        .iter()
        .filter_map(|index| text.code_unit_at(*index))
        .fold(mix(hash, units as i32), |hash, unit| {
            mix(hash, i32::from(unit))
        })
}

/// A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits.
fn mix_number(hash: i32, number: f64) -> i32 {
    let low = number - (number / 2_147_483_648.0).floor() * 2_147_483_648.0;
    let whole = low.floor();
    mix(
        mix(hash, whole as i32),
        ((low - whole) * 1024.0).floor() as i32,
    )
}

pub fn mix_value(hash: i32, value: JsValue) -> i32 {
    if value.is_undefined() {
        mix(hash, 1)
    } else if value.is_null() {
        mix(hash, 2)
    } else if value.is_boolean() {
        mix(hash, if value.is_truthy() { 4 } else { 3 })
    } else if value.is_number() {
        mix_number(mix(hash, 5), host::number(value))
    } else if value.is_string() {
        mix_text(mix(hash, 6), value.read::<JsString>())
    } else if host::is_array(value) {
        host::elements(value).fold(mix(mix(hash, 7), host::length(value) as i32), mix_value)
    } else {
        let keys = host::keys(value);
        let hash = mix(mix(hash, 8), host::length(keys) as i32);
        host::elements(keys)
            .map(host::text)
            .fold(hash, |hash, key| {
                mix_value(mix_text(hash, key), host::get(value, key))
            })
    }
}

pub fn mix_issues(hash: i32, issues: &[ZodIssue]) -> i32 {
    issues
        .iter()
        .fold(mix(hash, issues.len() as i32), |hash, issue| {
            let hash = mix(
                mix_text(hash, code(&issue.details)),
                issue.path.len() as i32,
            );
            let hash = issue.path.iter().fold(hash, |hash, key| match *key {
                PathKey::Number(index) => mix(hash, index as i32),
                PathKey::Name(name) => mix_text(hash, name),
            });
            let hash = mix_text(hash, &*issue.message);
            match &issue.details {
                Details::InvalidUnion { errors } => errors
                    .iter()
                    .fold(hash, |hash, branch| mix_issues(hash, branch)),
                Details::InvalidKey { issues } => mix_issues(hash, issues),
                _ => hash,
            }
        })
}

fn code(details: &Details) -> Text {
    match details {
        Details::InvalidType { .. } => "invalid_type",
        Details::InvalidValue { .. } => "invalid_value",
        Details::TooBig(_) => "too_big",
        Details::TooSmall(_) => "too_small",
        Details::InvalidFormat(_) => "invalid_format",
        Details::NotMultipleOf { .. } => "not_multiple_of",
        Details::UnrecognizedKeys { .. } => "unrecognized_keys",
        Details::InvalidKey { .. } => "invalid_key",
        Details::InvalidUnion { .. } | Details::NoMatchingDiscriminator { .. } => "invalid_union",
        Details::Custom => "custom",
    }
}

fn list(values: impl IntoIterator<Item = JsValue>) -> JsValue {
    let array = host::new_array(0);
    for value in values {
        host::push(array, value);
    }
    array
}

pub fn record<const N: usize>(fields: [(Text, JsValue); N]) -> JsValue {
    let object = host::new_object();
    for (key, value) in fields {
        host::set(object, key, value);
    }
    object
}

impl PathKey {
    pub fn value(self) -> JsValue {
        match self {
            Self::Number(number) => number.into(),
            Self::Name(name) => name.into(),
        }
    }
}

/// An issue with its fields in the order of libraries/zod/program.mjs.
fn show(issue: &ZodIssue) -> JsValue {
    let shown = record([("code", code(&issue.details).into())]);
    let set = |key, value: JsValue| host::set(shown, key, value);
    let set_text =
        |key, text: Option<Text>| text.into_iter().for_each(|text| set(key, text.into()));
    match &issue.details {
        Details::InvalidType {
            expected,
            received,
            format,
        } => {
            set("expected", (*expected).into());
            set_text("received", *received);
            set_text("format", *format);
        }
        Details::InvalidValue { values } => {
            set("values", list(values.iter().map(|value| value.value())))
        }
        Details::TooBig(bound) => show_bound(bound, "maximum", &set),
        Details::TooSmall(bound) => show_bound(bound, "minimum", &set),
        Details::InvalidFormat(format) => {
            let (name, key, value) = match format {
                Format::Named {
                    format, pattern, ..
                } => (*format, "pattern", *pattern),
                Format::Regex { pattern } => ("regex", "pattern", Some(*pattern)),
                Format::Includes(part) => ("includes", "includes", Some(*part)),
                Format::StartsWith(prefix) => ("starts_with", "prefix", Some(*prefix)),
                Format::EndsWith(suffix) => ("ends_with", "suffix", Some(*suffix)),
            };
            set("format", name.into());
            if value.is_some() {
                set("origin", "string".into());
            }
            set_text(key, value);
        }
        Details::NotMultipleOf { divisor } => {
            set("origin", "number".into());
            set("divisor", (*divisor).into());
        }
        Details::UnrecognizedKeys { keys } => {
            set("keys", list(keys.iter().map(|key| (*key).into())))
        }
        Details::InvalidKey { issues } => {
            set("origin", "record".into());
            set("issues", list(issues.iter().map(show)));
        }
        Details::InvalidUnion { errors } => set(
            "errors",
            list(errors.iter().map(|branch| list(branch.iter().map(show)))),
        ),
        Details::NoMatchingDiscriminator {
            discriminator,
            options,
        } => {
            set("discriminator", (*discriminator).into());
            set("options", list(options.iter().map(|option| option.value())));
            set("note", "No matching discriminator".into());
            set("errors", list([]));
        }
        Details::Custom => {}
    }
    set("path", list(issue.path.iter().map(|key| key.value())));
    set("message", (*issue.message).into());
    shown
}

fn show_bound(bound: &Bound, key: Text, set: &dyn Fn(Text, JsValue)) {
    set("origin", bound.origin.into());
    set(key, bound.limit.into());
    set("inclusive", bound.inclusive.into());
    if bound.exact {
        set("exact", true.into());
    }
    if let Some(note) = bound.note {
        set("note", note.into());
    }
}

/// Zod's `flattenError`.
fn flatten(issues: &[ZodIssue]) -> JsValue {
    let (form, fields) = (host::new_array(0), host::new_object());
    for issue in issues {
        let messages = match issue.path.first() {
            None => form,
            Some(key) => {
                let name = host::to_text(key.value());
                if !host::has_own(fields, name) {
                    host::set(fields, name, host::new_array(0));
                }
                host::get(fields, name)
            }
        };
        host::push(messages, (*issue.message).into());
    }
    record([("formErrors", form), ("fieldErrors", fields)])
}

pub fn success(value: JsValue) -> JsValue {
    record([("success", true.into()), ("data", value)])
}

pub fn failure(issues: &[ZodIssue]) -> JsValue {
    record([
        ("success", false.into()),
        ("issues", list(issues.iter().map(show))),
        ("flat", flatten(issues)),
    ])
}
