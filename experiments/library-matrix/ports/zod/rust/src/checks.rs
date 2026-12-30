//! Zod's checks: refinements that run on a value after its schema accepted the type.

use std::cell::Cell;

use mires::{JsString, JsValue};

use crate::host::{self, Text};
use crate::issue::{Bound, Details, ErrorText, Format, Issue, PathKey, Payload};

thread_local! {
    static HIGH_SURROGATE: Cell<JsValue> = Cell::new(host::regexp("[\\uD800-\\uDBFF]", ""));
    static LINE_BREAKS: Cell<JsValue> = Cell::new(host::regexp("[\\t\\n\\r]", "g"));
}

pub struct Check {
    pub kind: CheckKind,
    pub error: ErrorText,
    pub abort: bool,
}

pub enum CheckKind {
    LessThan {
        value: f64,
        inclusive: bool,
    },
    GreaterThan {
        value: f64,
        inclusive: bool,
    },
    MultipleOf(f64),
    SafeInteger,
    MaxLength(f64),
    MinLength(f64),
    Length(f64),
    Pattern {
        format: Text,
        label: Text,
        pattern: JsValue,
    },
    Url,
    Regex(JsValue),
    Includes(Text),
    StartsWith(Text),
    EndsWith(Text),
    Overwrite(fn(JsString) -> JsString),
    Refine {
        holds: fn(JsValue) -> bool,
        path: Vec<PathKey>,
    },
    SuperRefine(fn(JsValue, &mut Payload)),
}

impl Check {
    /// The length a container may have at most, for Zod's `capSize`; `None` ends the search.
    pub fn size_cap(&self) -> Option<Option<f64>> {
        match self.kind {
            CheckKind::MaxLength(limit) | CheckKind::Length(limit) => Some(Some(limit)),
            CheckKind::MinLength(_) => Some(None),
            _ => None,
        }
    }

    /// Zod's `when`: length checks run even after an issue, on any value that has a length.
    pub fn applies(&self, value: JsValue) -> Option<bool> {
        self.size_cap().map(|_| {
            !value.is_null() && !value.is_undefined() && !host::get(value, "length").is_undefined()
        })
    }

    pub fn run(&self, payload: &mut Payload) {
        let input = payload.value;
        let details = match &self.kind {
            CheckKind::LessThan { value, inclusive } => {
                let number = host::number(input);
                if if *inclusive {
                    number <= *value
                } else {
                    number < *value
                } {
                    return;
                }
                Details::TooBig(Bound {
                    origin: "number",
                    limit: *value,
                    inclusive: *inclusive,
                    exact: false,
                    note: None,
                })
            }
            CheckKind::GreaterThan { value, inclusive } => {
                let number = host::number(input);
                if if *inclusive {
                    number >= *value
                } else {
                    number > *value
                } {
                    return;
                }
                Details::TooSmall(Bound {
                    origin: "number",
                    limit: *value,
                    inclusive: *inclusive,
                    exact: false,
                    note: None,
                })
            }
            CheckKind::MultipleOf(divisor) => {
                if float_safe_remainder(host::number(input), *divisor) == 0.0 {
                    return;
                }
                Details::NotMultipleOf { divisor: *divisor }
            }
            CheckKind::SafeInteger => return self.safe_integer(payload),
            CheckKind::MaxLength(limit) => {
                if measure(input, |units| units > *limit) <= *limit {
                    return;
                }
                Details::TooBig(size(input, *limit, false))
            }
            CheckKind::MinLength(limit) => {
                if measure(input, |units| units >= *limit && units < limit * 2.0) >= *limit {
                    return;
                }
                Details::TooSmall(size(input, *limit, false))
            }
            CheckKind::Length(limit) => {
                let length = measure(input, |units| units >= *limit && units <= limit * 2.0);
                if length == *limit && host::get(input, "length").is_number() {
                    return;
                }
                let bound = size(input, *limit, true);
                if length > *limit {
                    Details::TooBig(bound)
                } else {
                    Details::TooSmall(bound)
                }
            }
            CheckKind::Pattern {
                format,
                label,
                pattern,
            } => {
                if matches(*pattern, input) {
                    return;
                }
                Details::InvalidFormat(Format::Named {
                    format,
                    label,
                    pattern: Some(host::to_text(*pattern)),
                })
            }
            CheckKind::Url => {
                let trimmed = host::trim(input.read());
                if host::can_parse_url(trimmed) {
                    payload.value = host::replace(trimmed, LINE_BREAKS.get(), "").into();
                    return;
                }
                Details::InvalidFormat(Format::Named {
                    format: "url",
                    label: "URL",
                    pattern: None,
                })
            }
            CheckKind::Regex(pattern) => {
                if matches(*pattern, input) {
                    return;
                }
                Details::InvalidFormat(Format::Regex {
                    pattern: host::to_text(*pattern),
                })
            }
            CheckKind::Includes(part) => {
                if host::includes(input.read(), part) {
                    return;
                }
                Details::InvalidFormat(Format::Includes(part))
            }
            CheckKind::StartsWith(prefix) => {
                if host::starts_with(input.read(), prefix) {
                    return;
                }
                Details::InvalidFormat(Format::StartsWith(prefix))
            }
            CheckKind::EndsWith(suffix) => {
                if host::ends_with(input.read(), suffix) {
                    return;
                }
                Details::InvalidFormat(Format::EndsWith(suffix))
            }
            CheckKind::Overwrite(change) => {
                payload.value = change(input.read()).into();
                return;
            }
            CheckKind::Refine { holds, path } => {
                if !holds(input) {
                    payload
                        .issues
                        .push(self.issue(Details::Custom, input).at(path.clone()));
                }
                return;
            }
            CheckKind::SuperRefine(refine) => return refine(input, payload),
        };
        payload.issues.push(self.issue(details, input));
    }

    fn issue(&self, details: Details, input: JsValue) -> Issue {
        Issue::new(details, input, &self.error).resuming(!self.abort)
    }

    fn safe_integer(&self, payload: &mut Payload) {
        const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
        let input = payload.value;
        let number = host::number(input);
        if number.fract() != 0.0 || !number.is_finite() {
            let details = Details::InvalidType {
                expected: "int",
                received: None,
                format: Some("safeint"),
            };
            payload
                .issues
                .push(self.issue(details, input).resuming(false));
        } else if number.abs() > MAX_SAFE_INTEGER {
            let bound = |limit| Bound {
                origin: "int",
                limit,
                inclusive: true,
                exact: false,
                note: Some("Integers must be within the safe integer range."),
            };
            let details = if number > 0.0 {
                Details::TooBig(bound(MAX_SAFE_INTEGER))
            } else {
                Details::TooSmall(bound(-MAX_SAFE_INTEGER))
            };
            payload.issues.push(self.issue(details, input));
        }
    }
}

/// `addIssue` of a super refinement.
pub fn add_issue(payload: &mut Payload, path: Vec<PathKey>, message: String) {
    let mut issue = Issue::new(Details::Custom, payload.value, &None)
        .resuming(true)
        .at(path);
    issue.message = Some(message.into());
    payload.issues.push(issue);
}

fn size(input: JsValue, limit: f64, exact: bool) -> Bound {
    let origin = if host::is_array(input) {
        "array"
    } else if input.is_string() {
        "string"
    } else {
        "unknown"
    };
    Bound {
        origin,
        limit,
        inclusive: true,
        exact,
        note: None,
    }
}

fn matches(pattern: JsValue, input: JsValue) -> bool {
    host::set_last_index(pattern, 0);
    host::test(pattern, input)
}

fn float_safe_remainder(value: f64, step: f64) -> f64 {
    let ratio = value / step;
    let rounded = host::round(ratio);
    let tolerance = 4.0 * f64::EPSILON * ratio.abs().max(1.0);
    if (ratio - rounded).abs() < tolerance {
        0.0
    } else {
        ratio - rounded
    }
}

/// The length of a string, in code points if `counts` tells that they can matter for its UTF-16 units, or the
/// `length` of any other value as the number it is compared as.
fn measure(input: JsValue, counts: impl Fn(f64) -> bool) -> f64 {
    if !input.is_string() {
        return host::to_number(host::get(input, "length"));
    }
    let units = host::length(input) as f64;
    if counts(units) {
        code_points(input)
    } else {
        units
    }
}

/// Zod's `codePointLength`: UTF-16 units, with each surrogate pair counted once.
fn code_points(input: JsValue) -> f64 {
    let text: JsString = input.read();
    let units = text.len();
    if !host::test(HIGH_SURROGATE.get(), input) {
        return units as f64;
    }
    let surrogate = |index, kind| {
        text.code_unit_at(index)
            .is_some_and(|unit| unit & 0xfc00 == kind)
    };
    let mut count = units;
    let mut index = 0;
    while index + 1 < units {
        if surrogate(index, 0xd800) && surrogate(index + 1, 0xdc00) {
            count -= 1;
            index += 1;
        }
        index += 1;
    }
    count as f64
}
