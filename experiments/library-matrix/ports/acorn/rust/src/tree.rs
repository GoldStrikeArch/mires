//! The ESTree JSON of the `detail` cases.

use mires::{JsArray, JsObject, JsValue};

use crate::ast::{Node, Value};
use crate::host::utf16_string;
use crate::parser::Comment;
use crate::source::{Position, Source, SourceLocation};
use crate::text::Text;
use crate::walk::{fields, type_ordinal, Sink, NODE_TYPES};

struct Tree<'s> {
    json: JsObject,
    source: &'s Source<'s>,
}

pub fn node(node: &Node, source: &Source) -> JsObject {
    let json = JsObject::new().with_prop("type", NODE_TYPES[type_ordinal(&node.kind)].into());
    span(
        json,
        source,
        (node.start, node.end),
        node.loc.as_deref(),
        node.range.is_some(),
    );
    fields(&node.kind, &mut Tree { json, source });
    json
}

pub fn comment(comment: &Comment, source: &Source) -> JsObject {
    let json =
        JsObject::new().with_prop("type", if comment.block { "Block" } else { "Line" }.into());
    span(
        json,
        source,
        (comment.start, comment.end),
        comment.loc.as_ref(),
        comment.range.is_some(),
    );
    json.with_prop("value", comment.text.into())
}

fn span(
    json: JsObject,
    source: &Source,
    (start, end): (usize, usize),
    loc: Option<&SourceLocation>,
    has_range: bool,
) {
    let start = source.utf16_offset(start);
    let end = source.utf16_offset(end);
    json.set("start", start);
    json.set("end", end);
    if let Some(loc) = loc {
        let loc = JsObject::new()
            .with_prop("start", position(&loc.start))
            .with_prop("end", position(&loc.end));
        json.set("loc", loc);
    }
    if has_range {
        let mut range = JsArray::<JsValue>::new();
        range.push(start.into());
        range.push(end.into());
        json.set("range", range.as_value());
    }
}

fn position(position: &Position) -> JsValue {
    JsObject::new()
        .with_prop("line", position.line.into())
        .with_prop("column", position.column.into())
        .as_value()
}

fn text_value(text: &Text) -> JsValue {
    match text {
        Text::Utf8(text) => (&**text).into(),
        Text::Utf16(units) => utf16_string(units),
    }
}

impl Tree<'_> {
    fn child_value(&self, child: Option<&Node>) -> JsValue {
        child.map_or(JsValue::null(), |child| node(child, self.source).as_value())
    }
}

impl Sink for Tree<'_> {
    fn text(&mut self, name: &str, text: &str) {
        self.json.set(name, text);
    }

    fn optional_text(&mut self, name: &str, text: Option<&str>) {
        self.json
            .set(name, text.map_or(JsValue::null(), JsValue::from));
    }

    fn cooked(&mut self, text: Option<&Text>) {
        self.json
            .set("cooked", text.map_or(JsValue::null(), text_value));
    }

    fn flag(&mut self, name: &str, value: bool) {
        self.json.set(name, value);
    }

    fn child(&mut self, name: &str, node: Option<&Node>) {
        self.json.set(name, self.child_value(node));
    }

    fn list<'n, 'a: 'n>(
        &mut self,
        name: &str,
        nodes: impl ExactSizeIterator<Item = Option<&'n Node<'a>>>,
    ) {
        let mut array = JsArray::<JsValue>::new();
        for node in nodes {
            array.push(self.child_value(node));
        }
        self.json.set(name, array.as_value());
    }

    fn value(&mut self, value: &Value) {
        let json = match value {
            Value::Null | Value::BigInt(_) => JsValue::null(),
            Value::Boolean(value) => (*value).into(),
            Value::Number(value) => (*value).into(),
            Value::String(text) => text_value(text),
            Value::RegExp(regexp) => regexp
                .value
                .map_or(JsValue::null(), |_| JsObject::new().as_value()),
        };
        self.json.set("value", json);
        match value {
            Value::BigInt(digits) => {
                self.json.set("bigint", digits.as_str());
            }
            Value::RegExp(regexp) => {
                let regex = JsObject::new()
                    .with_prop("pattern", regexp.pattern.into())
                    .with_prop("flags", (&*regexp.flags).into());
                self.json.set("regex", regex);
            }
            _ => {}
        }
    }
}
