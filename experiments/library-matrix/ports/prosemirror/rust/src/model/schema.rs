use std::ops::Index;
use std::rc::Rc;

use mires::collections::HashMap;

use super::automaton::{self, State};
use super::content_match::{ContentMatch, MatchId};
use super::{set_from, Attrs, Error, Fragment, Json, Mark, Marks, Node, Result, Text};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeTypeId(pub(super) usize);

/// Marks are ordered by their position in the schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MarkTypeId(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whitespace {
    Pre,
    Normal,
}

#[derive(Default)]
pub struct AttributeSpec {
    pub name: &'static str,
    pub default: Option<Json>,
    /// The allowed type names, separated by `|`.
    pub validate: Option<&'static str>,
}

#[derive(Default)]
pub struct NodeSpec {
    pub name: &'static str,
    pub content: &'static str,
    pub marks: Option<&'static str>,
    pub group: &'static str,
    pub inline: bool,
    pub atom: bool,
    pub attrs: Vec<AttributeSpec>,
    pub code: bool,
    pub whitespace: Option<Whitespace>,
    pub defining: bool,
    pub defining_as_context: bool,
    pub defining_for_content: bool,
    pub isolating: bool,
    pub linebreak_replacement: bool,
}

#[derive(Default)]
pub struct MarkSpec {
    pub name: &'static str,
    pub attrs: Vec<AttributeSpec>,
    pub non_inclusive: bool,
    pub excludes: Option<&'static str>,
    pub group: &'static str,
}

struct Attribute {
    default: Option<Json>,
    types: Option<Vec<&'static str>>,
}

impl Attribute {
    fn validate(&self, type_name: &str, name: &str, value: &Json) -> Result<()> {
        match &self.types {
            Some(types) if !types.contains(&value.type_name()) => Err(Error::Validation(format!(
                "Expected value of type {} for attribute {name} on type {type_name}, got {}",
                types.join(","),
                value.type_name()
            ))),
            _ => Ok(()),
        }
    }
}

/// The attributes of a type of node or mark.
struct Attributes {
    by_name: HashMap<&'static str, Attribute>,
    /// What all nodes without attributes of their own share. `None` if one is required.
    defaults: Option<Attrs>,
}

impl Attributes {
    fn new(specs: Vec<AttributeSpec>) -> Self {
        let attribute = |spec: AttributeSpec| Attribute {
            default: spec.default,
            types: spec.validate.map(|types| types.split('|').collect()),
        };
        let by_name: HashMap<&'static str, Attribute> = specs
            .into_iter()
            .map(|spec| (spec.name, attribute(spec)))
            .collect();
        let defaults = by_name
            .iter()
            .map(|(name, attr)| Some((name, attr.default.clone()?)))
            .collect();
        Attributes { by_name, defaults }
    }

    fn has_required(&self) -> bool {
        self.by_name.values().any(|attr| attr.default.is_none())
    }

    fn compute(&self, type_name: &str, values: Option<&Attrs>) -> Result<Attrs> {
        if let (None, Some(defaults)) = (values, &self.defaults) {
            return Ok(defaults.clone());
        }
        let given = |name: &str| match values {
            None => Some(Json::Null),
            Some(values) => values.get(name).cloned(),
        };
        self.by_name
            .iter()
            .map(|(name, attr)| {
                let value = match (given(name), &attr.default) {
                    (Some(value), _) => {
                        attr.validate(type_name, name, &value)?;
                        value
                    }
                    (None, Some(default)) => default.clone(),
                    (None, None) => {
                        let message = format!("No value supplied for attribute {name}");
                        return Err(Error::Range(message));
                    }
                };
                Ok((name, value))
            })
            .collect()
    }

    fn check(&self, kind: &str, type_name: &str, values: &Attrs) -> Result<()> {
        for (name, _) in values.iter() {
            if !self.by_name.contains_key(name) {
                return Err(Error::range(format!(
                    "Unsupported attribute {name} for {kind} of type {type_name}"
                )));
            }
        }
        self.by_name.iter().try_for_each(|(name, attr)| {
            attr.validate(type_name, name, values.get(name).unwrap_or(&Json::Null))
        })
    }
}

pub struct NodeType {
    pub id: NodeTypeId,
    pub name: Rc<str>,
    pub spec: NodeSpec,
    is_block: bool,
    is_text: bool,
    attrs: Attributes,
    content_match: MatchId,
    inline_content: bool,
    /// The marks that the content can have. `None` allows all.
    mark_set: Option<Vec<MarkTypeId>>,
}

impl NodeType {
    fn new(index: usize, mut spec: NodeSpec) -> Self {
        NodeType {
            id: NodeTypeId(index),
            name: spec.name.into(),
            is_block: !(spec.inline || spec.name == "text"),
            is_text: spec.name == "text",
            attrs: Attributes::new(std::mem::take(&mut spec.attrs)),
            spec,
            content_match: MatchId::EMPTY,
            inline_content: false,
            mark_set: None,
        }
    }

    pub fn is_text(&self) -> bool {
        self.is_text
    }

    pub fn is_inline(&self) -> bool {
        !self.is_block
    }

    pub fn is_block(&self) -> bool {
        self.is_block
    }

    pub fn inline_content(&self) -> bool {
        self.inline_content
    }

    pub fn is_textblock(&self) -> bool {
        self.is_block && self.inline_content
    }

    pub fn is_leaf(&self) -> bool {
        self.content_match == MatchId::EMPTY
    }

    pub fn is_atom(&self) -> bool {
        self.is_leaf() || self.spec.atom
    }

    pub fn whitespace(&self) -> Whitespace {
        self.spec.whitespace.unwrap_or(if self.spec.code {
            Whitespace::Pre
        } else {
            Whitespace::Normal
        })
    }

    pub fn is_in_group(&self, group: &str) -> bool {
        self.spec.group.split(' ').any(|name| name == group)
    }

    pub fn has_required_attrs(&self) -> bool {
        self.attrs.has_required()
    }

    /// Whether a node of this type can be made up to fill required content.
    pub fn is_generatable(&self) -> bool {
        !(self.is_text() || self.has_required_attrs())
    }

    pub fn default_attrs(&self) -> Option<&Attrs> {
        self.attrs.defaults.as_ref()
    }

    pub fn check_attrs(&self, values: &Attrs) -> Result<()> {
        self.attrs.check("node", &self.name, values)
    }

    pub fn allows_mark_type(&self, ty: MarkTypeId) -> bool {
        match &self.mark_set {
            Some(allowed) => allowed.contains(&ty),
            None => true,
        }
    }

    pub fn allows_marks(&self, marks: &[Mark]) -> bool {
        self.mark_set.is_none() || marks.iter().all(|mark| self.allows_mark_type(mark.ty.id))
    }

    pub fn allowed_marks(&self, marks: &Marks) -> Marks {
        if self.allows_marks(marks) {
            return marks.clone();
        }
        let allowed = marks
            .iter()
            .filter(|mark| self.allows_mark_type(mark.ty.id));
        Rc::new(allowed.cloned().collect())
    }
}

pub struct MarkType {
    pub id: MarkTypeId,
    pub name: Rc<str>,
    pub spec: MarkSpec,
    attrs: Attributes,
    excluded: Vec<MarkTypeId>,
}

impl MarkType {
    pub fn create(self: &Rc<Self>, attrs: Option<&Attrs>) -> Result<Mark> {
        Ok(Mark {
            ty: self.clone(),
            attrs: self.attrs.compute(&self.name, attrs)?,
        })
    }

    pub fn excludes(&self, other: MarkTypeId) -> bool {
        self.excluded.contains(&other)
    }

    pub fn is_in_set(&self, set: &[Mark]) -> bool {
        set.iter().any(|mark| mark.ty.id == self.id)
    }

    pub fn check_attrs(&self, values: &Attrs) -> Result<()> {
        self.attrs.check("mark", &self.name, values)
    }
}

/// The node types of a schema, by name and by id.
pub struct NodeTypes {
    list: Vec<NodeType>,
    by_name: HashMap<&'static str, NodeTypeId>,
}

impl NodeTypes {
    fn new(specs: Vec<NodeSpec>) -> Self {
        let specs = specs.into_iter().enumerate();
        let list: Vec<NodeType> = specs
            .map(|(index, spec)| NodeType::new(index, spec))
            .collect();
        let by_name = list.iter().map(|ty| (ty.spec.name, ty.id)).collect();
        NodeTypes { list, by_name }
    }

    pub fn iter(&self) -> impl Iterator<Item = &NodeType> {
        self.list.iter()
    }

    pub fn named(&self, name: &str) -> Option<&NodeType> {
        self.by_name.get(name).map(|&id| &self[id])
    }

    fn id(&self, name: &str) -> Result<NodeTypeId> {
        let found = self.by_name.get(name).copied();
        found.ok_or_else(|| Error::range(format!("Unknown node type: {name}")))
    }
}

impl Index<NodeTypeId> for NodeTypes {
    type Output = NodeType;

    fn index(&self, id: NodeTypeId) -> &NodeType {
        &self.list[id.0]
    }
}

/// The node and mark types of a document. Types and the states of their content expressions refer to
/// each other by index, so that the cyclic graph is owned here and needs no reference counting.
pub struct Schema {
    node_types: NodeTypes,
    mark_types: HashMap<&'static str, Rc<MarkType>>,
    states: Vec<State>,
    text: NodeTypeId,
    top: NodeTypeId,
    linebreak_replacement: Option<NodeTypeId>,
    /// The content of all text nodes.
    pub(super) no_content: Fragment,
}

impl Schema {
    pub fn new(nodes: Vec<NodeSpec>, marks: Vec<MarkSpec>) -> Result<Rc<Schema>> {
        let mut node_types = NodeTypes::new(nodes);
        let (text, top) = (node_types.id("text")?, node_types.id("doc")?);
        let replaces_linebreak = |ty: &&NodeType| ty.spec.linebreak_replacement;
        let linebreak_replacement = node_types.iter().find(replaces_linebreak).map(|ty| ty.id);

        // The first state is `MatchId::EMPTY`.
        let mut states = vec![State::new(true)];
        let mark_ids = marks.iter().enumerate();
        let mark_ids = mark_ids.map(|(index, mark)| (mark.name, MarkTypeId(index)));
        let mark_ids: HashMap<&str, MarkTypeId> = mark_ids.collect();
        let mut compiled: HashMap<&str, MatchId> = HashMap::new();
        let mut content = Vec::new();
        for ty in node_types.iter() {
            let source = ty.spec.content;
            let start = match compiled.get(source) {
                Some(&start) => start,
                None => {
                    let start = automaton::compile(source, &node_types)?
                        .map_or(MatchId::EMPTY, |part| automaton::append(&mut states, part));
                    compiled.insert(source, start);
                    start
                }
            };
            let first = states[start.0].next.first();
            let inline_content = first.is_some_and(|(ty, _)| node_types[*ty].is_inline());
            let mark_set = match ty.spec.marks {
                Some("_") => None,
                Some("") => Some(Vec::new()),
                Some(names) => Some(gather_marks(&marks, &mark_ids, names)?),
                None => (!inline_content).then(Vec::new),
            };
            content.push((start, inline_content, mark_set));
        }
        for (ty, (start, inline_content, mark_set)) in node_types.list.iter_mut().zip(content) {
            ty.content_match = start;
            ty.inline_content = inline_content;
            ty.mark_set = mark_set;
        }

        let excluded = marks
            .iter()
            .enumerate()
            .map(|(index, spec)| match spec.excludes {
                None => Ok(vec![MarkTypeId(index)]),
                Some("") => Ok(Vec::new()),
                Some(names) => gather_marks(&marks, &mark_ids, names),
            })
            .collect::<Result<Vec<_>>>()?;
        let mark_types = marks
            .into_iter()
            .zip(excluded)
            .enumerate()
            .map(|(index, (mut spec, excluded))| {
                let ty = MarkType {
                    id: MarkTypeId(index),
                    name: spec.name.into(),
                    attrs: Attributes::new(std::mem::take(&mut spec.attrs)),
                    spec,
                    excluded,
                };
                (ty.spec.name, Rc::new(ty))
            })
            .collect();
        Ok(Rc::new(Schema {
            node_types,
            mark_types,
            states,
            text,
            top,
            linebreak_replacement,
            no_content: Fragment::default(),
        }))
    }

    pub fn node_type(&self, id: NodeTypeId) -> &NodeType {
        &self.node_types[id]
    }

    pub fn mark_type(&self, name: &str) -> Option<&Rc<MarkType>> {
        self.mark_types.get(name)
    }

    pub fn type_named(&self, name: &str) -> Result<NodeTypeId> {
        self.node_types.id(name)
    }

    pub fn text_type(&self) -> NodeTypeId {
        self.text
    }

    pub fn top_type(&self) -> NodeTypeId {
        self.top
    }

    /// The inline leaf that stands for a line break in nodes that do not keep newlines.
    pub fn linebreak_replacement(&self) -> Option<NodeTypeId> {
        self.linebreak_replacement
    }

    pub(super) fn state(&self, id: MatchId) -> &State {
        &self.states[id.0]
    }

    /// The start of a type's content.
    pub fn content_match(self: &Rc<Self>, ty: NodeTypeId) -> ContentMatch<'_> {
        self.content_match_at(self.node_type(ty).content_match)
    }

    pub fn content_match_at(self: &Rc<Self>, id: MatchId) -> ContentMatch<'_> {
        ContentMatch::new(self, id)
    }

    /// The automaton that a content expression compiles to, as text.
    pub fn describe_expression(&self, source: &str) -> Result<String> {
        let states = automaton::compile(source, &self.node_types)?;
        let states = states.unwrap_or_else(|| vec![State::new(true)]);
        Ok(automaton::describe(&states, &self.node_types))
    }

    pub fn compatible_content(self: &Rc<Self>, a: NodeTypeId, b: NodeTypeId) -> bool {
        a == b || self.content_match(a).compatible(self.content_match(b))
    }

    pub fn create(
        self: &Rc<Self>,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
        content: Fragment,
        marks: &[Mark],
    ) -> Result<Node> {
        let node_type = self.node_type(ty);
        if node_type.is_text() {
            return Err(Error::range("NodeType.create can't construct text nodes"));
        }
        let attrs = node_type.attrs.compute(&node_type.name, attrs)?;
        Ok(Node::new(self, ty, attrs, content, set_from(marks)))
    }

    /// Creates a node after checking that the content is valid for it.
    pub fn node(
        self: &Rc<Self>,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
        content: Vec<Node>,
    ) -> Result<Node> {
        let content = Fragment::from_nodes(content);
        self.check_content(ty, &content)?;
        self.create(ty, attrs, content, &[])
    }

    pub fn text(self: &Rc<Self>, text: String, marks: &[Mark]) -> Result<Node> {
        if text.is_empty() {
            return Err(Error::range("Empty text nodes are not allowed"));
        }
        let defaults = &self.node_type(self.text_type()).attrs.defaults;
        Ok(Node::new_text(
            self,
            defaults.clone().unwrap_or_default(),
            Text::new(text),
            set_from(marks),
        ))
    }

    /// Creates a node and adds what is missing around its content. `None` if that is impossible.
    pub fn create_and_fill(
        self: &Rc<Self>,
        ty: NodeTypeId,
        attrs: Option<&Attrs>,
        content: Fragment,
    ) -> Result<Option<Node>> {
        let node_type = self.node_type(ty);
        let attrs = node_type.attrs.compute(&node_type.name, attrs)?;
        let start = self.content_match(ty);
        let filled = || {
            let content = if content.size() > 0 {
                start.fill_before(&content, false, 0)?.append(&content)
            } else {
                content
            };
            let after = start.match_nodes(content.nodes())?.fill_to_end()?;
            Some(content.append(&after))
        };
        Ok(filled().map(|content| Node::new(self, ty, attrs, content, Marks::default())))
    }

    pub fn valid_content(self: &Rc<Self>, ty: NodeTypeId, content: &Fragment) -> bool {
        let end = self.content_match(ty).match_nodes(content.nodes());
        let node_type = self.node_type(ty);
        end.is_some_and(|end| end.valid_end())
            && content
                .nodes()
                .iter()
                .all(|node| node_type.allows_marks(node.marks()))
    }

    pub fn check_content(self: &Rc<Self>, ty: NodeTypeId, content: &Fragment) -> Result<()> {
        if self.valid_content(ty, content) {
            return Ok(());
        }
        let text = Text::new(content.to_string());
        let start = text.cut(0, text.len().min(50));
        let name = &self.node_type(ty).name;
        Err(Error::range(format!(
            "Invalid content for node {name}: {}",
            start.as_str()
        )))
    }
}

/// The types that a list of mark and group names stands for.
fn gather_marks(
    marks: &[MarkSpec],
    ids: &HashMap<&str, MarkTypeId>,
    names: &str,
) -> Result<Vec<MarkTypeId>> {
    let mut found = Vec::new();
    for name in names.split(' ') {
        if let Some(&id) = ids.get(name) {
            found.push(id);
            continue;
        }
        let known = found.len();
        for (index, mark) in marks.iter().enumerate() {
            if name == "_" || mark.group.split(' ').any(|group| group == name) {
                found.push(MarkTypeId(index));
            }
        }
        if found.len() == known {
            return Err(Error::range(format!("Unknown mark type: '{name}'")));
        }
    }
    Ok(found)
}
