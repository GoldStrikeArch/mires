//! The digest: node counts by type and a hash over everything the walk reports.

use mires::JsObject;

use crate::ast::{Node, Value};
use crate::parser::Comment;
use crate::source::{Source, SourceLocation};
use crate::text::Text;
use crate::walk::{fields, type_ordinal, Sink, NODE_TYPES};

const PRIME: u32 = 0x0100_0193;
const TWO_32: f64 = 4_294_967_296.0;
const TWO_53: f64 = 9_007_199_254_740_992.0;

pub struct Digest<'s> {
    source: &'s Source<'s>,
    pub hash: i32,
    pub nodes: u32,
    counts: [u32; NODE_TYPES.len()],
}

impl<'s> Digest<'s> {
    pub fn new(source: &'s Source<'s>) -> Self {
        Self {
            source,
            hash: 0x811c_9dc5_u32 as i32,
            nodes: 0,
            counts: [0; NODE_TYPES.len()],
        }
    }

    fn mix(&mut self, value: u32) {
        self.hash = (self.hash ^ value as i32).wrapping_mul(PRIME as i32);
    }

    fn units(&mut self, text: &str) {
        let mut length = 0;
        for unit in text.encode_utf16() {
            self.mix(unit.into());
            length += 1;
        }
        self.mix(length + 1);
    }

    fn text_units(&mut self, text: &Text) {
        match text {
            Text::Utf8(text) => self.units(text),
            Text::Utf16(units) => {
                for &unit in units {
                    self.mix(unit.into());
                }
                self.mix(units.len() as u32 + 1);
            }
        }
    }

    fn span(
        &mut self,
        start: usize,
        end: usize,
        loc: Option<&SourceLocation>,
        range: Option<&(usize, usize)>,
    ) {
        self.offset(start);
        self.offset(end);
        if let Some(SourceLocation { start, end }) = loc {
            self.mix(start.line);
            self.mix(start.column as u32);
            self.mix(end.line);
            self.mix(end.column as u32);
        }
        if let Some(&(start, end)) = range {
            self.offset(start);
            self.offset(end);
        }
    }

    fn offset(&mut self, offset: usize) {
        self.mix(self.source.utf16_offset(offset) as u32);
    }

    pub fn node(&mut self, node: &Node) {
        let ordinal = type_ordinal(&node.kind);
        self.nodes += 1;
        self.counts[ordinal] += 1;
        self.mix(ordinal as u32 + 1);
        self.span(
            node.start,
            node.end,
            node.loc.as_deref(),
            node.range.as_deref(),
        );
        fields(&node.kind, self);
    }

    pub fn comment(&mut self, comment: &Comment) {
        self.mix(comment.block.into());
        self.span(
            comment.start,
            comment.end,
            comment.loc.as_ref(),
            comment.range.as_ref(),
        );
        self.units(comment.text);
    }

    /// Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be.
    fn number(&mut self, value: f64) {
        if value == f64::INFINITY {
            self.mix(u32::MAX);
            return;
        }
        let mut scaled = value;
        let mut scale: i32 = 0;
        while scaled >= TWO_53 {
            scaled /= TWO_32;
            scale += 1;
        }
        while scaled != 0.0 && scaled < 1.0 {
            scaled *= TWO_32;
            scale -= 1;
        }
        let whole = scaled.floor();
        self.mix(scale as u32);
        self.mix((whole / TWO_32).floor() as u32);
        self.mix((whole % TWO_32) as u32);
        if scaled != whole {
            let high = (scaled - whole) * TWO_32;
            self.mix(high.floor() as u32);
            self.mix(((high - high.floor()) * TWO_32) as u32);
        }
    }

    /// The counts of the node types that occur.
    pub fn types(&self) -> JsObject {
        let types = JsObject::new();
        for (name, &count) in NODE_TYPES.iter().zip(&self.counts) {
            if count > 0 {
                types.set(name, count);
            }
        }
        types
    }
}

impl Sink for Digest<'_> {
    fn text(&mut self, _name: &str, text: &str) {
        self.units(text);
    }

    fn optional_text(&mut self, _name: &str, text: Option<&str>) {
        match text {
            None => self.mix(0),
            Some(text) => self.units(text),
        }
    }

    fn cooked(&mut self, text: Option<&Text>) {
        match text {
            None => self.mix(0),
            Some(text) => self.text_units(text),
        }
    }

    fn flag(&mut self, _name: &str, value: bool) {
        self.mix(value.into());
    }

    fn child(&mut self, _name: &str, node: Option<&Node>) {
        match node {
            None => self.mix(0),
            Some(node) => self.node(node),
        }
    }

    fn list<'n, 'a: 'n>(
        &mut self,
        name: &str,
        nodes: impl ExactSizeIterator<Item = Option<&'n Node<'a>>>,
    ) {
        self.mix(nodes.len() as u32);
        for node in nodes {
            self.child(name, node);
        }
    }

    fn value(&mut self, value: &Value) {
        match value {
            Value::Null => self.mix(0),
            Value::Boolean(value) => {
                self.mix(1);
                self.mix((*value).into());
            }
            Value::Number(value) => {
                self.mix(2);
                self.number(*value);
            }
            Value::String(text) => {
                self.mix(3);
                self.text_units(text);
            }
            Value::BigInt(digits) => {
                self.mix(4);
                self.units(digits);
            }
            Value::RegExp(regexp) => {
                self.mix(5);
                self.units(regexp.pattern);
                self.units(&regexp.flags);
                self.mix(regexp.value.is_some().into());
            }
        }
    }
}
