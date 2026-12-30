use super::content::Content;
use crate::model::{attrs, Error, Fragment, Json, Node, ResolvedPos, Result, Slice};
use crate::transform::{ReplaceStep, Step, Transform};

/// The value as text, or the message of the error.
pub fn message(result: Result<impl ToString>) -> String {
    match result {
        Ok(value) => value.to_string(),
        Err(error) => error.to_string(),
    }
}

fn node_json<const N: usize>(ty: &str, fields: [(&str, Json); N]) -> Json {
    tagged("type", ty, fields)
}

fn step_json<const N: usize>(ty: &str, fields: [(&str, Json); N]) -> Json {
    tagged("stepType", ty, fields)
}

fn tagged<const N: usize>(tag: &str, value: &str, fields: [(&str, Json); N]) -> Json {
    let tag = (tag, Json::string(value));
    let fields = [tag].into_iter().chain(fields);
    Json::Object(
        fields
            .map(|(name, value)| (name.to_owned(), value))
            .collect(),
    )
}

/// Invalid calls, slices and JSON.
pub fn probe(content: &Content, doc: &Node) -> Result<Vec<String>> {
    let schema = &content.schema;
    let types = &content.types;
    let size = doc.content().size();
    let text = |text: &str| schema.text(text.into(), &[]);
    let p = schema.node(types.paragraph, None, vec![text("a\"b\n😀")?])?;
    let quote = schema.node(types.blockquote, None, vec![p.clone()])?;
    let deep = Slice::new(Fragment::from_node(quote), 2, 2);
    let half_open = Slice::new(Fragment::from_node(p.clone()), 0, 1);
    let em = [content.mark("em", None)?];
    let top =
        |pos: Result<ResolvedPos>, side: fn(&ResolvedPos, usize) -> Result<usize>| side(&pos?, 0);
    let edit = |change: &dyn Fn(&mut Transform) -> Result<()>| {
        let mut tr = Transform::new(doc.clone());
        change(&mut tr)?;
        Ok::<Node, Error>(tr.doc().clone())
    };
    let node = |json: Json| message(Node::from_json(schema, &json));
    let step = |json: Json| message(Step::from_json(schema, &json).map(|step| step.id()));
    let one = || Json::Number(1);
    let two = || Json::Number(2);
    let x = || Json::string("x");
    Ok(vec![
        message(schema.type_named("nope").map(|_| "")),
        message(text("")),
        message(content.leaf(schema.text_type(), None)),
        message(content.leaf(types.image, None)),
        message(content.leaf(types.image, Some(&attrs([("src", Json::Number(5))])))),
        message(content.leaf(
            types.image,
            Some(&attrs([
                ("src", Json::string("/")),
                ("alt", Json::Bool(false)),
            ])),
        )),
        message(
            content
                .mark("comment", Some(&attrs([])))
                .map(|mark| mark.ty.name.clone()),
        ),
        message(schema.node(types.paragraph, None, vec![p])),
        message(schema.node(
            types.code_block,
            None,
            vec![schema.text("x".into(), &em)?, text("y")?],
        )),
        message(doc.resolve(size + 1)),
        message(doc.resolve(size)),
        message(top(doc.resolve(0), ResolvedPos::before)),
        message(top(doc.resolve(0), ResolvedPos::after)),
        message(doc.node_at(size + 3).map(|_| "")),
        message(doc.replace(0, 0, &deep)),
        message(doc.replace(0, 0, &half_open)),
        deep.to_string(),
        message(Slice::from_json(schema, Some(&deep.to_json())).map(|slice| slice == deep)),
        Slice::max_open(deep.content.clone()).to_string(),
        message(edit(&|tr| {
            tr.set_block_type(0, size, types.blockquote, None)
        })),
        message(edit(&|tr| {
            tr.set_node_markup(0, Some(types.table), None, None)
        })),
        message(edit(&|tr| {
            tr.step(Step::Replace(ReplaceStep {
                from: 0,
                to: size,
                slice: Slice::default(),
                structure: false,
            }))
        })),
        node(Json::Null),
        node(node_json("text", [])),
        node(node_json("nope", [])),
        node(node_json("paragraph", [("content", x())])),
        node(node_json("paragraph", [("marks", x())])),
        node(node_json(
            "text",
            [
                ("text", x()),
                ("marks", Json::Array(vec![node_json("nope", [])])),
            ],
        )),
        node(node_json(
            "heading",
            [("attrs", Json::object([("level", Json::string("1"))]))],
        )),
        node(node_json(
            "heading",
            [
                ("attrs", Json::object([("level", Json::Number(4))])),
                (
                    "content",
                    Json::Array(vec![node_json("text", [("text", x())])]),
                ),
            ],
        )),
        step(Json::object([])),
        step(step_json("nope", [])),
        step(step_json(
            "replace",
            [("from", Json::string("1")), ("to", two())],
        )),
        step(step_json("replaceAround", [("from", one()), ("to", two())])),
        step(step_json("addMark", [("from", one())])),
        step(step_json("attr", [("pos", one())])),
        step(step_json(
            "markSet",
            [("steps", Json::Array(vec![step_json("attr", [])]))],
        )),
    ])
}
