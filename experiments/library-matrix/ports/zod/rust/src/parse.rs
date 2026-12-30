//! `run` and `parse` of every schema that is not a container.

use mires::JsValue;

use crate::host;
use crate::issue::{finalize_all, Details, Issue, Payload, ZodIssue};
use crate::memo::Context;
use crate::ordered::Literal;
use crate::schema::{resolve, Def, OptIn, Schema};
use crate::{containers, object, record, union};

/// Zod's `safeParse`.
pub fn safe_parse(schema: &Schema, value: JsValue) -> Result<JsValue, Vec<ZodIssue>> {
    let result = schema.run(Payload::new(value), &mut Context::new());
    if result.issues.is_empty() {
        Ok(result.value)
    } else {
        Err(finalize_all(result.issues))
    }
}

impl Schema {
    pub fn run(&self, payload: Payload, ctx: &mut Context) -> Payload {
        let result = self.parse(payload, ctx);
        if self.checks.is_empty() {
            result
        } else {
            self.run_checks(result)
        }
    }

    fn run_checks(&self, mut payload: Payload) -> Payload {
        if payload.memo {
            return payload;
        }
        let mut aborted = payload.is_aborted(0);
        for check in &self.checks {
            match check.applies(payload.value) {
                Some(applies) if payload.is_explicitly_aborted() || !applies => continue,
                None if aborted => continue,
                _ => {}
            }
            let start = payload.issues.len();
            check.run(&mut payload);
            if payload.issues.len() == start {
                continue;
            }
            payload.attach_schema(start, &self.error);
            aborted = aborted || payload.is_aborted(start);
        }
        payload
    }

    pub fn invalid_type(&self, payload: Payload, expected: host::Text) -> Payload {
        let issue = Issue::new(
            Details::InvalidType {
                expected,
                received: None,
                format: None,
            },
            payload.value,
            &self.error,
        );
        payload.fail(issue)
    }

    fn parse(&self, mut payload: Payload, ctx: &mut Context) -> Payload {
        let value = payload.value;
        match &self.def {
            Def::String { coerce } => {
                if *coerce {
                    payload.value = host::coerce_text(value).unwrap_or(value);
                }
                if payload.value.is_string() {
                    payload
                } else {
                    self.invalid_type(payload, "string")
                }
            }
            Def::Number { coerce } => {
                if *coerce {
                    payload.value = host::coerce_number(value).unwrap_or(value);
                }
                self.number(payload)
            }
            Def::Boolean { coerce } => {
                if *coerce {
                    payload.value = value.is_truthy().into();
                }
                if payload.value.is_boolean() {
                    payload
                } else {
                    self.invalid_type(payload, "boolean")
                }
            }
            Def::Null if value.is_null() => payload,
            Def::Null => self.invalid_type(payload, "null"),
            Def::Undefined if value.is_undefined() => payload,
            Def::Undefined => self.invalid_type(payload, "undefined"),
            Def::Any => payload,
            Def::Never => self.invalid_type(payload, "never"),
            Def::Choice { values, set } => {
                if Literal::read(value).is_some_and(|value| set.contains(value)) {
                    payload
                } else {
                    payload.fail(Issue::new(
                        Details::InvalidValue {
                            values: values.clone(),
                        },
                        value,
                        &self.error,
                    ))
                }
            }
            Def::Array(element) => self.memoized(payload, ctx, |payload, ctx| {
                containers::array(self, element, payload, ctx)
            }),
            Def::Tuple { items, rest } => self.memoized(payload, ctx, |payload, ctx| {
                containers::tuple(self, items, rest.as_deref(), payload, ctx)
            }),
            Def::Object(def) => self.memoized(payload, ctx, |payload, ctx| {
                object::parse(self, def, payload, ctx)
            }),
            Def::Record { key, value } => self.memoized(payload, ctx, |payload, ctx| {
                record::parse(self, key, value, payload, ctx)
            }),
            Def::Union(options) => union::parse(self, options, payload, ctx),
            Def::DiscriminatedUnion(def) => union::parse_discriminated(self, def, payload, ctx),
            Def::Intersection(left, right) => containers::intersection(left, right, payload, ctx),
            Def::Optional(inner) => {
                if !value.is_undefined() {
                    return inner.run(payload, ctx);
                }
                if inner.optin() == OptIn::Defaulted {
                    let result = inner.run(Payload::new(value), ctx);
                    payload.value = if result.issues.is_empty() {
                        result.value
                    } else {
                        JsValue::undefined()
                    };
                }
                payload
            }
            Def::Nullable(_) if value.is_null() => payload,
            Def::Nullable(inner) => inner.run(payload, ctx),
            Def::Default(inner, default) => {
                if !value.is_undefined() {
                    payload = inner.run(payload, ctx);
                }
                if payload.value.is_undefined() {
                    payload.value = host::shallow_clone(*default);
                }
                payload
            }
            Def::Catch(inner, caught) => {
                let result = inner.run(Payload::new(value), ctx);
                if result.issues.is_empty() {
                    payload.value = result.value;
                    payload.memo |= result.memo;
                } else {
                    payload.value = catch_value(*caught, &finalize_all(result.issues));
                }
                payload
            }
            Def::Transform(transform) => {
                ctx.guard(value);
                payload.value = transform(value, &mut payload);
                payload
            }
            Def::Pipe(from, to) => {
                let mut left = from.run(payload, ctx);
                if left
                    .issues
                    .iter()
                    .any(|issue| !issue.is_unrecognized_keys())
                {
                    left.aborted = true;
                    return left;
                }
                to.run(
                    Payload {
                        issues: left.issues,
                        ..Payload::new(left.value)
                    },
                    ctx,
                )
            }
            Def::Lazy { getter, inner } => resolve(getter, inner).run(payload, ctx),
        }
    }

    fn number(&self, payload: Payload) -> Payload {
        let input = payload.value;
        let number = input.try_read::<f64>().ok();
        if number.is_some_and(f64::is_finite) {
            return payload;
        }
        let details = Details::InvalidType {
            expected: "number",
            received: number.map(host::number_text),
            format: None,
        };
        payload.fail(Issue::new(details, input, &self.error))
    }
}

/// Zod's `constantCatch`: the function gets the finished issues, and ignores them.
fn catch_value(caught: JsValue, _issues: &[ZodIssue]) -> JsValue {
    caught
}
