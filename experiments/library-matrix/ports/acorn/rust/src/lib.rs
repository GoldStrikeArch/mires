//! acorn 8.19.2's `parse`. Entry of the port: decodes the parameters, parses every source and walks
//! its AST.

#![forbid(unsafe_code)]

mod ast;
mod chars;
mod classes;
mod context;
mod digest;
mod error;
mod expressions;
mod functions;
mod host;
mod literals;
mod lval;
mod modules;
mod objects;
mod parser;
mod regexp;
mod regexp_class;
mod scope;
mod source;
mod statements;
mod subscripts;
mod text;
mod token;
mod tokenizer;
mod tree;
mod unicode_properties;
mod unicode_tables;
mod walk;
mod words;

use mires::{js_export, FromJs, JsArray, JsObject, JsValue};

use crate::digest::Digest;
use crate::error::Failure;
use crate::parser::{Options, Parser};
use crate::source::Source;

#[derive(FromJs)]
#[js(rename_all = "camelCase")]
struct Input {
    sources: Vec<String>,
    source_type: String,
    ecma_version: u32,
    locations: bool,
    ranges: bool,
    comments: bool,
    detail: bool,
}

impl Input {
    fn options(&self) -> Options {
        Options {
            ecma_version: if self.ecma_version >= 2015 {
                self.ecma_version - 2009
            } else {
                self.ecma_version
            },
            in_module: self.source_type == "module",
            locations: self.locations,
            ranges: self.ranges,
            comments: self.comments,
        }
    }
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let input = match Input::from_js(input) {
        Ok(input) => input,
        Err(error) => error.throw(),
    };
    let mut files = JsArray::new();
    for text in &input.sources {
        files.push(parse_source(&Source::new(text), &input).as_value());
    }
    JsObject::new()
        .with_prop("files", files.as_value())
        .as_value()
}

fn parse_source(source: &Source, input: &Input) -> JsObject {
    let mut parser = Parser::new(source, input.options());
    let program = match parser.parse() {
        Ok(program) => program,
        Err(failure) => return rejection(*failure),
    };
    let mut digest = Digest::new(source);
    digest.node(&program);
    for comment in &parser.comments {
        digest.comment(comment);
    }
    let result = JsObject::new()
        .with_prop("ok", true.into())
        .with_prop("nodes", digest.nodes.into())
        .with_prop("types", digest.types().as_value())
        .with_prop("comments", parser.comments.len().into())
        .with_prop("hash", digest.hash.into());
    if !input.detail {
        return result;
    }
    let mut comments = JsArray::new();
    for comment in &parser.comments {
        comments.push(tree::comment(comment, source).as_value());
    }
    result
        .with_prop("tree", tree::node(&program, source).as_value())
        .with_prop("commentList", comments.as_value())
}

fn rejection(failure: Failure) -> JsObject {
    let Failure::Syntax(error) = failure else {
        unreachable!("the tokenizer handles malformed template escapes")
    };
    JsObject::new()
        .with_prop("ok", false.into())
        .with_prop("message", error.message.as_str().into())
        .with_prop("pos", error.pos.into())
        .with_prop("line", error.line.into())
        .with_prop("column", error.column.into())
        .with_prop("raisedAt", error.raised_at.into())
}
