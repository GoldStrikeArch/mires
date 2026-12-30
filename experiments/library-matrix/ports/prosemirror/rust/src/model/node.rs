use std::cell::{OnceCell, RefCell};
use std::fmt;
use std::rc::Rc;

use super::content_match::ContentMatch;
use super::fragment::Visitor;
use super::replace::replace;
use super::resolved_pos::{ResolveCache, ResolvedPos};
use super::{
    same_set, Attrs, Error, Fields, Fragment, Json, Mark, MarkType, Marks, NodeType, NodeTypeId,
    Result, Schema, Slice, Text,
};

/// A node of the persistent document tree. Clones share it.
#[derive(Clone)]
pub struct Node(Rc<NodeData>);

struct NodeData {
    schema: Rc<Schema>,
    ty: NodeTypeId,
    attrs: Attrs,
    marks: Marks,
    body: Body,
    /// Only made for nodes that positions are resolved in, which are whole documents.
    resolve_cache: OnceCell<RefCell<ResolveCache>>,
}

enum Body {
    Text(Text),
    Content(Fragment),
}

impl Node {
    fn with_body(
        schema: &Rc<Schema>,
        ty: NodeTypeId,
        attrs: Attrs,
        marks: Marks,
        body: Body,
    ) -> Self {
        Node(Rc::new(NodeData {
            schema: schema.clone(),
            ty,
            attrs,
            marks,
            body,
            resolve_cache: OnceCell::new(),
        }))
    }

    pub(super) fn new(
        schema: &Rc<Schema>,
        ty: NodeTypeId,
        attrs: Attrs,
        content: Fragment,
        marks: Marks,
    ) -> Self {
        Node::with_body(schema, ty, attrs, marks, Body::Content(content))
    }

    pub(super) fn new_text(schema: &Rc<Schema>, attrs: Attrs, text: Text, marks: Marks) -> Self {
        Node::with_body(schema, schema.text_type(), attrs, marks, Body::Text(text))
    }

    pub fn schema(&self) -> &Rc<Schema> {
        &self.0.schema
    }

    pub fn type_id(&self) -> NodeTypeId {
        self.0.ty
    }

    pub fn ty(&self) -> &NodeType {
        self.0.schema.node_type(self.0.ty)
    }

    pub fn attrs(&self) -> &Attrs {
        &self.0.attrs
    }

    pub fn marks(&self) -> &Marks {
        &self.0.marks
    }

    pub fn content(&self) -> &Fragment {
        match &self.0.body {
            Body::Content(content) => content,
            Body::Text(_) => &self.0.schema.no_content,
        }
    }

    pub fn text(&self) -> Option<&Text> {
        match &self.0.body {
            Body::Text(text) => Some(text),
            Body::Content(_) => None,
        }
    }

    pub fn is_text(&self) -> bool {
        matches!(self.0.body, Body::Text(_))
    }

    pub fn is_leaf(&self) -> bool {
        self.ty().is_leaf()
    }

    pub fn node_size(&self) -> usize {
        match &self.0.body {
            Body::Text(text) => text.len(),
            Body::Content(_) if self.is_leaf() => 1,
            Body::Content(content) => 2 + content.size(),
        }
    }

    pub fn child_count(&self) -> usize {
        self.content().child_count()
    }

    pub fn child(&self, index: usize) -> &Node {
        &self.content().nodes()[index]
    }

    pub fn maybe_child(&self, index: usize) -> Option<&Node> {
        self.content().nodes().get(index)
    }

    pub fn ptr_eq(&self, other: &Node) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    pub(super) fn resolve_cache(&self) -> &RefCell<ResolveCache> {
        self.0.resolve_cache.get_or_init(RefCell::default)
    }

    pub fn nodes_between(&self, from: usize, to: usize, visit: &mut Visitor<'_>) {
        self.content().nodes_between(from, to, 0, Some(self), visit);
    }

    pub fn same_markup(&self, other: &Node) -> bool {
        self.0.ty == other.0.ty
            && self.0.attrs == other.0.attrs
            && same_set(&self.0.marks, &other.0.marks)
    }

    /// Whether this node has a type and attributes, and no marks.
    pub fn has_markup(&self, ty: NodeTypeId, attrs: Option<&Attrs>) -> bool {
        let same_attrs = match attrs.or(self.0.schema.node_type(ty).default_attrs()) {
            Some(attrs) => self.0.attrs == *attrs,
            None => self.0.attrs.is_empty(),
        };
        self.0.ty == ty && same_attrs && self.0.marks.is_empty()
    }

    fn with(&self, marks: Marks, body: Body) -> Node {
        Node::with_body(&self.0.schema, self.0.ty, self.0.attrs.clone(), marks, body)
    }

    /// The same node with other content.
    pub fn copy(&self, content: Fragment) -> Node {
        if content.ptr_eq(self.content()) {
            return self.clone();
        }
        self.with(self.0.marks.clone(), Body::Content(content))
    }

    fn with_text(&self, text: Text) -> Node {
        self.with(self.0.marks.clone(), Body::Text(text))
    }

    /// One text node for this one and the next, if both are text with the same marks.
    pub(super) fn join_text(&self, next: &Node) -> Option<Node> {
        match (self.text(), next.text()) {
            (Some(text), Some(more)) if self.same_markup(next) => {
                Some(self.with_text(text.concat(more)))
            }
            _ => None,
        }
    }

    /// The same node with other marks.
    pub fn mark(&self, marks: Marks) -> Node {
        if Rc::ptr_eq(&marks, &self.0.marks) {
            return self.clone();
        }
        let body = match &self.0.body {
            Body::Text(text) => Body::Text(text.clone()),
            Body::Content(content) => Body::Content(content.clone()),
        };
        self.with(marks, body)
    }

    /// The node with only the content between two offsets.
    pub fn cut(&self, from: usize, to: usize) -> Node {
        match &self.0.body {
            Body::Text(text) if from == 0 && to == text.len() => self.clone(),
            Body::Text(text) => self.with_text(text.cut(from, to)),
            Body::Content(content) if from == 0 && to == content.size() => self.clone(),
            Body::Content(content) => self.copy(content.cut(from, to)),
        }
    }

    pub fn slice(&self, from: usize, to: usize, include_parents: bool) -> Result<Slice> {
        if from == to {
            return Ok(Slice::default());
        }
        let start = self.resolve(from)?;
        let end = self.resolve(to)?;
        let depth = if include_parents {
            0
        } else {
            start.shared_depth(to)
        };
        let offset = start.start(depth);
        let content = start.node(depth).content().cut(from - offset, to - offset);
        Ok(Slice::new(
            content,
            start.depth() - depth,
            end.depth() - depth,
        ))
    }

    pub fn replace(&self, from: usize, to: usize, slice: &Slice) -> Result<Node> {
        replace(&self.resolve(from)?, &self.resolve(to)?, slice)
    }

    pub fn node_at(&self, mut pos: usize) -> Result<Option<&Node>> {
        let mut node = self;
        loop {
            let found = node.content().find_index(pos)?;
            node = match node.maybe_child(found.index) {
                Some(child) if found.offset == pos || child.is_text() => return Ok(Some(child)),
                Some(child) => child,
                None => return Ok(None),
            };
            pos -= found.offset + 1;
        }
    }

    pub fn resolve(&self, pos: usize) -> Result<ResolvedPos> {
        ResolvedPos::resolve_cached(self, pos)
    }

    pub fn range_has_mark(&self, from: usize, to: usize, ty: &MarkType) -> bool {
        let mut found = false;
        if to > from {
            self.nodes_between(from, to, &mut |node, _, _| {
                found = found || ty.is_in_set(node.marks());
                !found
            });
        }
        found
    }

    pub fn content_match_at(&self, index: usize) -> ContentMatch<'_> {
        self.0
            .schema
            .content_match(self.0.ty)
            .match_nodes(&self.content().nodes()[..index])
            .expect("Called contentMatchAt on a node with invalid content")
    }

    pub fn can_replace(&self, from: usize, to: usize, replacement: &Fragment) -> bool {
        self.content_match_at(from)
            .match_nodes(replacement.nodes())
            .and_then(|start| start.match_nodes(&self.content().nodes()[to..]))
            .is_some_and(|end| end.valid_end())
            && replacement
                .nodes()
                .iter()
                .all(|node| self.ty().allows_marks(node.marks()))
    }

    pub fn can_replace_with(&self, from: usize, to: usize, ty: NodeTypeId, marks: &[Mark]) -> bool {
        self.ty().allows_marks(marks)
            && self
                .content_match_at(from)
                .match_type(ty)
                .and_then(|start| start.match_nodes(&self.content().nodes()[to..]))
                .is_some_and(|end| end.valid_end())
    }

    /// Fails when this node or one below it breaks the schema.
    pub fn check(&self) -> Result<()> {
        let ty = self.ty();
        self.0.schema.check_content(self.0.ty, self.content())?;
        ty.check_attrs(&self.0.attrs)?;
        let mut copy = Marks::default();
        for mark in self.0.marks.iter() {
            mark.ty.check_attrs(&mark.attrs)?;
            copy = mark.add_to_set(&copy);
        }
        if !same_set(&copy, &self.0.marks) {
            let names: Vec<&str> = self.0.marks.iter().map(|mark| &*mark.ty.name).collect();
            return Err(Error::range(format!(
                "Invalid collection of marks for node {}: {}",
                ty.name,
                names.join(",")
            )));
        }
        self.content().nodes().iter().try_for_each(Node::check)
    }

    pub fn to_json(&self) -> Json {
        let mut fields = Fields::default();
        fields.insert("type".to_owned(), Json::String(self.ty().name.clone()));
        if !self.0.attrs.is_empty() {
            fields.insert("attrs".to_owned(), self.0.attrs.to_json());
        }
        if self.content().size() > 0 {
            fields.insert("content".to_owned(), self.content().to_json());
        }
        if !self.0.marks.is_empty() {
            let marks = self.0.marks.iter().map(Mark::to_json).collect();
            fields.insert("marks".to_owned(), Json::Array(marks));
        }
        if let Some(text) = self.text() {
            fields.insert("text".to_owned(), Json::string(text.as_str()));
        }
        Json::Object(fields)
    }

    pub fn from_json(schema: &Rc<Schema>, json: &Json) -> Result<Node> {
        if !matches!(json, Json::Object(_)) {
            return Err(Error::range("Invalid input for Node.fromJSON"));
        }
        let marks: Vec<Mark> = match json.get("marks") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(items)) => items
                .iter()
                .map(|item| Mark::from_json(schema, Some(item)))
                .collect::<Result<_>>()?,
            Some(_) => return Err(Error::range("Invalid mark data for Node.fromJSON")),
        };
        let name = json.get_str("type").unwrap_or_default();
        if name == "text" {
            let text = json.get_str("text");
            let text = text.ok_or_else(|| Error::range("Invalid text node in JSON"))?;
            return schema.text(text.to_owned(), &marks);
        }
        let content = Fragment::from_json(schema, json.get("content"))?;
        let ty = schema.type_named(name)?;
        schema.create(ty, json.get_attrs().as_ref(), content, &marks)
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other)
            || (self.same_markup(other)
                && match (&self.0.body, &other.0.body) {
                    (Body::Text(a), Body::Text(b)) => a == b,
                    (Body::Content(a), Body::Content(b)) => a == b,
                    _ => false,
                })
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for mark in self.0.marks.iter() {
            write!(f, "{}(", mark.ty.name)?;
        }
        if let Some(text) = self.text() {
            write_quoted(f, text.as_str())?;
        } else {
            f.write_str(&self.ty().name)?;
            if self.content().size() > 0 {
                f.write_str("(")?;
                self.content().fmt_nodes(f)?;
                f.write_str(")")?;
            }
        }
        self.0.marks.iter().try_for_each(|_| f.write_str(")"))
    }
}

/// Writes text as a JSON string.
fn write_quoted(f: &mut fmt::Formatter<'_>, text: &str) -> fmt::Result {
    f.write_str("\"")?;
    for char in text.chars() {
        match char {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\u{8}' => f.write_str("\\b")?,
            '\u{c}' => f.write_str("\\f")?,
            '\0'..='\u{1f}' => write!(f, "\\u{:04x}", u32::from(char))?,
            _ => write!(f, "{char}")?,
        }
    }
    f.write_str("\"")
}
