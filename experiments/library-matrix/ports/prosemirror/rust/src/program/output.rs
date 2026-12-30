use mires::{JsObject, JsValue, ToJs};

use super::collaboration::Round;
use super::hash::{hash_node, hash_string};
use crate::model::{find_diff_end, find_diff_start, Json, Node, Result};
use crate::transform::Step;

/// What a run did. The fields are in the order that the reference has them in.
#[derive(ToJs)]
pub struct Output {
    pub expressions: Vec<String>,
    pub probes: Vec<String>,
    pub phases: Vec<Vec<JsValue>>,
    pub operations: Vec<(u32, u32, u32)>,
    pub steps: Vec<usize>,
    pub differences: Vec<JsValue>,
    pub restored: (bool, bool),
    pub rounds: Vec<Vec<JsValue>>,
    pub hash: i32,
    #[js(skip_serializing_if_none)]
    pub detail: Option<Detail>,
}

/// The documents and steps themselves, on request.
#[derive(ToJs)]
pub struct Detail {
    pub start: JsValue,
    pub steps: Vec<JsValue>,
    pub rejections: Vec<String>,
    pub edited: JsValue,
    pub middle: String,
    pub rebased: Vec<Vec<JsValue>>,
    pub shared: JsValue,
}

// Not an implementation of `ToJs`: an export that has the type `Json` anywhere in its result does not
// link, because `Json` holds an `Rc`.
pub fn json_to_js(json: &Json) -> JsValue {
    match json {
        Json::Null => JsValue::null(),
        Json::Bool(value) => value.to_js(),
        Json::Number(value) => value.to_js(),
        Json::String(value) => value.to_js(),
        Json::Array(items) => items.iter().map(json_to_js).collect::<Vec<_>>().to_js(),
        Json::Object(fields) => {
            let object = JsObject::new();
            for (name, value) in fields {
                object.set(name, json_to_js(value));
            }
            object.into()
        }
    }
}

pub fn steps_to_js(steps: &[Step]) -> Vec<JsValue> {
    steps
        .iter()
        .map(|step| json_to_js(&step.to_json()))
        .collect()
}

/// The size of a document, its number of children, and hashes over its nodes and its text.
pub fn describe(doc: &Node) -> Result<Vec<JsValue>> {
    doc.check()?;
    let size = doc.content().size();
    let text = doc.content().text_between(0, size, "\n", "\u{fffc}");
    Ok(vec![
        size.to_js(),
        doc.child_count().to_js(),
        hash_node(0, doc).to_js(),
        hash_string(0, &text).to_js(),
    ])
}

/// Where the difference between two documents starts, and where it ends in each of them.
pub fn difference(a: &Node, b: &Node) -> JsValue {
    let (a, b) = (a.content(), b.content());
    let range = find_diff_start(a, b, 0).zip(find_diff_end(a, b, a.size(), b.size()));
    range
        .map(|(start, (end_a, end_b))| (start, end_a, end_b))
        .to_js()
}

pub fn round(round: &Round) -> Result<Vec<JsValue>> {
    let counts = [
        round.first,
        round.sent,
        round.second,
        round.rebased.len(),
        round.cursor,
    ];
    let mut row: Vec<JsValue> = counts.iter().map(ToJs::to_js).collect();
    row.extend(describe(&round.doc)?);
    row.push(round.equal.to_js());
    Ok(row)
}
