//! Builds the described schema with the combinators, as libraries/zod/program.mjs does.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use mires::JsValue;

use crate::checks::{Check, CheckKind};
use crate::functions;
use crate::host::{self, Text};
use crate::issue::{ErrorText, PathKey};
use crate::ordered::Literal;
use crate::schema::{Def, Schema, SchemaRef};

const EMAIL: &str = "^(?:[A-Za-z0-9_'+\\-]+\\.)*[A-Za-z0-9_'+\\-]*[A-Za-z0-9_+-]@(?:[A-Za-z0-9][A-Za-z0-9\\-]*\\.)+[A-Za-z]{2,}$";
const UUID: &str = "^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-8][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}|00000000-0000-0000-0000-000000000000|ffffffff-ffff-ffff-ffff-ffffffffffff)$";

/// Named schemas. Lazy schemas point back here weakly, so a recursive schema does not own itself.
type Definitions = RefCell<HashMap<Text, SchemaRef>>;

pub struct Builder {
    definitions: Rc<Definitions>,
}

impl Builder {
    /// The schema of the input, and the builder that keeps its definitions alive.
    pub fn build(input: JsValue) -> (Self, SchemaRef) {
        let builder = Self {
            definitions: Rc::default(),
        };
        let defs = host::get(input, "defs");
        if !defs.is_undefined() {
            for (name, description) in entries(defs) {
                let schema = builder.schema(description);
                builder.definitions.borrow_mut().insert(name, schema);
            }
        }
        let schema = builder.schema(host::get(input, "schema"));
        (builder, schema)
    }

    fn schema(&self, d: JsValue) -> SchemaRef {
        let checks = host::get(d, "checks");
        let base = self.base(d);
        Rc::new(if checks.is_undefined() {
            base
        } else {
            base.check(host::elements(checks).map(check))
        })
    }

    fn base(&self, d: JsValue) -> Schema {
        let part = |key| self.schema(host::get(d, key));
        let list = |key| {
            host::elements(host::get(d, key))
                .map(|item| self.schema(item))
                .collect::<Vec<_>>()
        };
        let coerce = host::get(d, "coerce").is_truthy();
        let simple = |def| Schema::new(def, message(d));
        match host::text(host::get(d, "type")) {
            "string" => simple(Def::String { coerce }),
            "number" => simple(Def::Number { coerce }),
            "boolean" => simple(Def::Boolean { coerce }),
            "int" => simple(Def::Number { coerce: false })
                .check([with_params(CheckKind::SafeInteger, d)]),
            "email" => format(
                d,
                CheckKind::Pattern {
                    format: "email",
                    label: "email address",
                    pattern: host::regexp(EMAIL, ""),
                },
            ),
            "uuid" => format(
                d,
                CheckKind::Pattern {
                    format: "uuid",
                    label: "UUID",
                    pattern: host::regexp(UUID, ""),
                },
            ),
            "url" => format(d, CheckKind::Url),
            "null" => simple(Def::Null),
            "undefined" => simple(Def::Undefined),
            "any" | "unknown" => Schema::new(Def::Any, None),
            "never" => simple(Def::Never),
            "literal" => Schema::choice(literals(host::get(d, "values")), message(d)),
            "enum" => Schema::choice(enum_values(host::get(d, "values")), message(d)),
            "array" => simple(Def::Array(part("element"))),
            "tuple" => {
                let rest = (!host::get(d, "rest").is_undefined()).then(|| part("rest"));
                simple(Def::Tuple {
                    items: list("items"),
                    rest,
                })
            }
            "object" => {
                let shape = entries(host::get(d, "shape"))
                    .map(|(key, field)| (key, self.schema(field)))
                    .collect();
                Schema::object(shape, self.catchall(d), message(d))
            }
            "record" => simple(Def::Record {
                key: part("key"),
                value: part("value"),
            }),
            "union" => simple(Def::Union(list("options"))),
            "discriminatedUnion" => Schema::discriminated_union(
                host::text(host::get(d, "discriminator")),
                list("options"),
                message(d),
            ),
            "intersection" => Schema::new(Def::Intersection(part("left"), part("right")), None),
            "optional" => Schema::new(Def::Optional(part("inner")), None),
            "nullable" => Schema::new(Def::Nullable(part("inner")), None),
            "default" => Schema::new(Def::Default(part("inner"), host::get(d, "value")), None),
            "catch" => Schema::new(Def::Catch(part("inner"), host::get(d, "value")), None),
            "transform" => Schema::new(
                Def::Transform(functions::transform(host::text(host::get(d, "name")))),
                None,
            ),
            "pipe" => Schema::new(Def::Pipe(part("in"), part("out")), None),
            "ref" => {
                let definitions = Rc::downgrade(&self.definitions);
                let name = host::text(host::get(d, "name"));
                Schema::lazy(move || definition(&definitions, name))
            }
            other => panic!("unknown schema type {other}"),
        }
    }

    fn catchall(&self, d: JsValue) -> Option<SchemaRef> {
        let catchall = host::get(d, "catchall");
        if !catchall.is_undefined() {
            return Some(self.schema(catchall));
        }
        match host::get(d, "mode").try_read::<Text>() {
            Ok("strict") => Some(Rc::new(Schema::new(Def::Never, None))),
            Ok("loose") => Some(Rc::new(Schema::new(Def::Any, None))),
            _ => None,
        }
    }
}

fn definition(definitions: &Weak<Definitions>, name: Text) -> SchemaRef {
    let definitions = definitions
        .upgrade()
        .expect("the definitions live as long as the schema");
    let schema = definitions.borrow().get(name).cloned();
    schema.unwrap_or_else(|| panic!("unknown definition {name}"))
}

fn entries(object: JsValue) -> impl Iterator<Item = (Text, JsValue)> {
    host::elements(host::keys(object))
        .map(host::text)
        .map(move |key| (key, host::get(object, key)))
}

fn message(d: JsValue) -> ErrorText {
    host::get(d, "message")
        .try_read::<&str>()
        .ok()
        .map(Into::into)
}

fn format(d: JsValue, kind: CheckKind) -> Schema {
    Schema::new(Def::String { coerce: false }, message(d)).check([with_params(kind, d)])
}

fn literals(values: JsValue) -> Vec<Literal> {
    host::elements(values).filter_map(Literal::read).collect()
}

/// Zod's `getEnumValues`, over the object that `z.enum` makes from the list.
fn enum_values(values: JsValue) -> Vec<Literal> {
    let entries = host::new_object();
    for value in host::elements(values) {
        host::set(entries, host::text(value), value);
    }
    literals(host::keys(entries))
}

fn with_params(kind: CheckKind, d: JsValue) -> Check {
    Check {
        kind,
        error: message(d),
        abort: host::get(d, "abort").is_truthy(),
    }
}

fn check(d: JsValue) -> Check {
    let value = host::get(d, "value");
    let text = |key| host::text(host::get(d, key));
    let kind = match text("check") {
        "minLength" => CheckKind::MinLength(host::number(value)),
        "maxLength" => CheckKind::MaxLength(host::number(value)),
        "length" => CheckKind::Length(host::number(value)),
        "regex" => CheckKind::Regex(host::regexp(
            text("pattern"),
            host::get(d, "flags").try_read().unwrap_or(""),
        )),
        "startsWith" => CheckKind::StartsWith(host::text(value)),
        "endsWith" => CheckKind::EndsWith(host::text(value)),
        "includes" => CheckKind::Includes(host::text(value)),
        "trim" => CheckKind::Overwrite(host::trim),
        "toLowerCase" => CheckKind::Overwrite(host::lower),
        "gt" => CheckKind::GreaterThan {
            value: host::number(value),
            inclusive: false,
        },
        "gte" => CheckKind::GreaterThan {
            value: host::number(value),
            inclusive: true,
        },
        "lt" => CheckKind::LessThan {
            value: host::number(value),
            inclusive: false,
        },
        "lte" => CheckKind::LessThan {
            value: host::number(value),
            inclusive: true,
        },
        "multipleOf" => CheckKind::MultipleOf(host::number(value)),
        "refine" => CheckKind::Refine {
            holds: functions::refinement(text("name")),
            path: path(host::get(d, "path")),
        },
        "superRefine" => CheckKind::SuperRefine(functions::super_refinement(text("name"))),
        other => panic!("unknown check {other}"),
    };
    with_params(kind, d)
}

fn path(keys: JsValue) -> Vec<PathKey> {
    if keys.is_undefined() {
        return Vec::new();
    }
    let key = |key: JsValue| {
        if key.is_number() {
            PathKey::Number(host::number(key))
        } else {
            PathKey::Name(host::text(key))
        }
    };
    host::elements(keys).map(key).collect()
}
