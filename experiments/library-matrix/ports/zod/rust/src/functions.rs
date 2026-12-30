//! The user-written functions of libraries/zod/functions.mjs.

use mires::{JsString, JsValue};

use crate::checks::add_issue;
use crate::host::{self, Text};
use crate::issue::{Details, Issue, PathKey, Payload};

pub fn transform(name: Text) -> fn(JsValue, &mut Payload) -> JsValue {
    match name {
        "size" => |value, _| host::length(value).into(),
        "cents" => |value, _| host::round(host::number(value) * 100.0).into(),
        "upper" => |value, _| host::upper(value.read()).into(),
        "split" => |value, _| host::split(value.read(), ","),
        "wrap" => |value, _| {
            let wrapped = host::new_object();
            host::set(wrapped, "value", value);
            wrapped
        },
        "fullName" => |value, _| {
            let part = |key| host::get(value, key).read::<JsString>();
            part("first").concat_str(" ").concat(part("last")).into()
        },
        "toNumber" => to_number,
        _ => panic!("unknown transform {name}"),
    }
}

fn to_number(value: JsValue, payload: &mut Payload) -> JsValue {
    let number = host::to_number(value);
    if !number.is_nan() {
        return number.into();
    }
    let mut issue = Issue::new(Details::Custom, value, &None).at(Vec::new());
    issue.message = Some("Not a number".into());
    payload.issues.push(issue);
    JsValue::undefined()
}

pub fn refinement(name: Text) -> fn(JsValue) -> bool {
    match name {
        "even" => |value| host::number(value) % 2.0 == 0.0,
        "noSpaces" => |value| !host::text(value).contains(' '),
        "passwordsMatch" => {
            |value| host::get(value, "password").strictly_equals(host::get(value, "confirm"))
        }
        "endAfterStart" => {
            |value| host::number(host::get(value, "end")) >= host::number(host::get(value, "start"))
        }
        "notEmpty" => |value| host::length(host::keys(value)) > 0,
        _ => panic!("unknown refinement {name}"),
    }
}

pub fn super_refinement(name: Text) -> fn(JsValue, &mut Payload) {
    match name {
        "uniqueItems" => unique_items,
        "totalMatches" => total_matches,
        _ => panic!("unknown super refinement {name}"),
    }
}

fn unique_items(items: JsValue, payload: &mut Payload) {
    for (index, item) in host::elements(items).enumerate() {
        if host::index_of(items, item) < index as i32 {
            add_issue(
                payload,
                vec![PathKey::Number(index as f64)],
                format!("Duplicate item at {index}"),
            );
        }
    }
}

fn total_matches(order: JsValue, payload: &mut Payload) {
    let field = |value, key| host::number(host::get(value, key));
    let sum = host::elements(host::get(order, "items")).fold(0.0, |sum, item| {
        sum + field(item, "qty") * field(item, "price")
    });
    if (sum - field(order, "total")).abs() > 0.005 {
        add_issue(
            payload,
            vec![PathKey::Name("total")],
            "Total does not match the items".to_owned(),
        );
    }
}
