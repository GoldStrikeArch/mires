use std::rc::Rc;

use mires::collections::HashMap;

use super::mark_step::{InlineMark, MarkChange, NodeMark};
use super::replace_step::{ReplaceAroundStep, ReplaceStep};
use super::{Mapping, StepMap};
use crate::model::{Error, Fields, Fragment, Json, Mark, Node, Result, Schema, Slice};

pub enum StepResult {
    Applied(Node),
    Failed(String),
}

impl StepResult {
    pub(super) fn failed(message: &str) -> Result<Self> {
        Ok(StepResult::Failed(message.into()))
    }

    /// Turns the errors that a step reports as its failure into a result.
    pub(super) fn from(applied: Result<Node>) -> Result<Self> {
        match applied {
            Ok(doc) => Ok(StepResult::Applied(doc)),
            Err(Error::Replace(message)) => Ok(StepResult::Failed(message)),
            Err(error) => Err(error),
        }
    }
}

/// An atomic change of a document that can be inverted, mapped through other changes and serialized.
#[derive(Clone)]
pub enum Step {
    Replace(ReplaceStep),
    ReplaceAround(ReplaceAroundStep),
    Mark(InlineMark),
    /// Several mark steps that are applied as one. None of them moves a position.
    MarkSet(Vec<InlineMark>),
    NodeMark(NodeMark),
    Attr {
        pos: usize,
        attr: Rc<str>,
        value: Json,
    },
    /// Sets an attribute of the document node itself.
    DocAttr {
        attr: Rc<str>,
        value: Json,
    },
}

impl Step {
    pub fn id(&self) -> &'static str {
        match self {
            Step::Replace(_) => "replace",
            Step::ReplaceAround(_) => "replaceAround",
            Step::Mark(step) => step.id(),
            Step::MarkSet(_) => "markSet",
            Step::NodeMark(step) => step.id(),
            Step::Attr { .. } => "attr",
            Step::DocAttr { .. } => "docAttr",
        }
    }

    pub fn apply(&self, doc: &Node) -> Result<StepResult> {
        match self {
            Step::Replace(step) => step.apply(doc),
            Step::ReplaceAround(step) => step.apply(doc),
            Step::Mark(step) => step.apply(doc),
            Step::MarkSet(steps) => {
                let mut doc = doc.clone();
                for step in steps {
                    match step.apply(&doc)? {
                        StepResult::Applied(next) => doc = next,
                        failed @ StepResult::Failed(_) => return Ok(failed),
                    }
                }
                Ok(StepResult::Applied(doc))
            }
            Step::NodeMark(step) => step.apply(doc),
            Step::Attr { pos, attr, value } => {
                let Some(node) = doc.node_at(*pos)? else {
                    return StepResult::failed("No node at attribute step's position");
                };
                let attrs = node.attrs().with(attr, value.clone());
                let created = node.schema().create(
                    node.type_id(),
                    Some(&attrs),
                    Fragment::default(),
                    node.marks(),
                );
                match created {
                    Ok(updated) => replace_node(doc, *pos, updated),
                    Err(Error::Validation(message)) => Ok(StepResult::Failed(message)),
                    Err(error) => Err(error),
                }
            }
            Step::DocAttr { attr, value } => {
                let attrs = doc.attrs().with(attr, value.clone());
                let content = doc.content().clone();
                let schema = doc.schema();
                match schema.create(doc.type_id(), Some(&attrs), content, doc.marks()) {
                    Ok(updated) => Ok(StepResult::Applied(updated)),
                    Err(Error::Validation(message)) => Ok(StepResult::Failed(message)),
                    Err(error) => Err(error),
                }
            }
        }
    }

    pub fn step_map(&self) -> StepMap {
        match self {
            Step::Replace(step) => {
                StepMap::new([(step.from, step.to - step.from, step.slice.size())])
            }
            Step::ReplaceAround(step) => StepMap::new([
                (step.from, step.gap_from - step.from, step.insert),
                (
                    step.gap_to,
                    step.to - step.gap_to,
                    step.slice.size() - step.insert,
                ),
            ]),
            _ => StepMap::default(),
        }
    }

    /// The step that undoes this one; `doc` is the document before it.
    pub fn invert(&self, doc: &Node) -> Result<Step> {
        Ok(match self {
            Step::Replace(step) => Step::Replace(ReplaceStep {
                from: step.from,
                to: step.from + step.slice.size(),
                slice: doc.slice(step.from, step.to, false)?,
                structure: false,
            }),
            Step::ReplaceAround(step) => Step::ReplaceAround(step.invert(doc)?),
            Step::Mark(step) => {
                let mut steps = step.invert(doc);
                match steps.pop() {
                    Some(only) if steps.is_empty() => Step::Mark(only),
                    last => {
                        steps.extend(last);
                        Step::MarkSet(steps)
                    }
                }
            }
            Step::MarkSet(steps) => {
                Step::MarkSet(steps.iter().flat_map(|step| step.invert(doc)).collect())
            }
            Step::NodeMark(step) => Step::NodeMark(step.invert(doc)?),
            Step::Attr { pos, attr, .. } => {
                let node = doc.node_at(*pos)?;
                let value = node.and_then(|node| node.attrs().get(attr).cloned());
                Step::Attr {
                    pos: *pos,
                    attr: attr.clone(),
                    value: value.unwrap_or(Json::Null),
                }
            }
            Step::DocAttr { attr, .. } => Step::DocAttr {
                attr: attr.clone(),
                value: doc.attrs().get(attr).cloned().unwrap_or(Json::Null),
            },
        })
    }

    /// The step with its positions mapped, or `None` if its content was deleted.
    pub fn mapped(&self, mapping: &Mapping) -> Option<Step> {
        match self {
            Step::Replace(step) => step.mapped(mapping).map(Step::Replace),
            Step::ReplaceAround(step) => step.mapped(mapping).map(Step::ReplaceAround),
            Step::Mark(step) => step.mapped(mapping).map(Step::Mark),
            Step::MarkSet(steps) => {
                let mapped = steps.iter().filter_map(|step| step.mapped(mapping));
                let mapped: Vec<_> = mapped.collect();
                (!mapped.is_empty()).then_some(Step::MarkSet(mapped))
            }
            Step::NodeMark(step) => {
                let pos = map_node_position(step.pos, mapping)?;
                Some(Step::NodeMark(NodeMark {
                    pos,
                    ..step.clone()
                }))
            }
            Step::Attr { pos, attr, value } => Some(Step::Attr {
                pos: map_node_position(*pos, mapping)?,
                attr: attr.clone(),
                value: value.clone(),
            }),
            Step::DocAttr { .. } => Some(self.clone()),
        }
    }

    /// One step with the effect of this one and `other` after it, where that is simple.
    pub fn merge(&self, other: &Step) -> Option<Step> {
        match (self, other) {
            (Step::Replace(step), Step::Replace(other)) => step.merge(other).map(Step::Replace),
            (Step::Mark(step), Step::Mark(other)) => step.merge(other).map(Step::Mark),
            _ => None,
        }
    }

    pub fn to_json(&self) -> Json {
        let mut fields = Fields::default();
        let mut field = |name: &str, value| {
            fields.insert(name.to_owned(), value);
        };
        field("stepType", Json::string(self.id()));
        match self {
            Step::Replace(step) => {
                field("from", Json::size(step.from));
                field("to", Json::size(step.to));
                if step.slice.size() > 0 {
                    field("slice", step.slice.to_json());
                }
                if step.structure {
                    field("structure", Json::Bool(true));
                }
            }
            Step::ReplaceAround(step) => {
                field("from", Json::size(step.from));
                field("to", Json::size(step.to));
                field("gapFrom", Json::size(step.gap_from));
                field("gapTo", Json::size(step.gap_to));
                field("insert", Json::size(step.insert));
                if step.slice.size() > 0 {
                    field("slice", step.slice.to_json());
                }
                if step.structure {
                    field("structure", Json::Bool(true));
                }
            }
            Step::Mark(step) => {
                field("mark", step.mark.to_json());
                field("from", Json::size(step.from));
                field("to", Json::size(step.to));
            }
            Step::MarkSet(steps) => {
                let steps = steps.iter().map(|step| Step::Mark(step.clone()).to_json());
                field("steps", Json::Array(steps.collect()));
            }
            Step::NodeMark(step) => {
                field("pos", Json::size(step.pos));
                field("mark", step.mark.to_json());
            }
            Step::Attr { pos, attr, value } => {
                field("pos", Json::size(*pos));
                field("attr", Json::String(attr.clone()));
                field("value", value.clone());
            }
            Step::DocAttr { attr, value } => {
                field("attr", Json::String(attr.clone()));
                field("value", value.clone());
            }
        }
        Json::Object(fields)
    }

    pub fn from_json(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
        let id = json.get_str("stepType");
        let id = id.ok_or_else(|| Error::range("Invalid input for Step.fromJSON"))?;
        let decode = DECODERS.with(|decoders| decoders.get(id).copied());
        let decode = decode.ok_or_else(|| Error::range(format!("No step type {id} defined")))?;
        decode(schema, json)
    }
}

type Decoder = fn(&Rc<Schema>, &Json) -> Result<Step>;

thread_local! {
    /// The functions that read steps, by the id of the step.
    static DECODERS: HashMap<&'static str, Decoder> = {
        let decoders: [(&'static str, Decoder); 9] = [
            ("replace", read_replace),
            ("replaceAround", read_replace_around),
            ("addMark", read_mark),
            ("removeMark", read_mark),
            ("markSet", read_mark_set),
            ("addNodeMark", read_add_node_mark),
            ("removeNodeMark", read_remove_node_mark),
            ("attr", read_attr),
            ("docAttr", read_doc_attr),
        ];
        decoders.into_iter().collect()
    };
}

fn invalid(name: &str) -> Error {
    Error::range(format!("Invalid input for {name}.fromJSON"))
}

fn position(json: &Json, field: &str, name: &str) -> Result<usize> {
    json.get_size(field).ok_or_else(|| invalid(name))
}

fn structure(json: &Json) -> bool {
    json.get("structure") == Some(&Json::Bool(true))
}

fn read_replace(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    Ok(Step::Replace(ReplaceStep {
        from: position(json, "from", "ReplaceStep")?,
        to: position(json, "to", "ReplaceStep")?,
        slice: Slice::from_json(schema, json.get("slice"))?,
        structure: structure(json),
    }))
}

fn read_replace_around(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    Ok(Step::ReplaceAround(ReplaceAroundStep {
        from: position(json, "from", "ReplaceAroundStep")?,
        to: position(json, "to", "ReplaceAroundStep")?,
        gap_from: position(json, "gapFrom", "ReplaceAroundStep")?,
        gap_to: position(json, "gapTo", "ReplaceAroundStep")?,
        insert: position(json, "insert", "ReplaceAroundStep")?,
        slice: Slice::from_json(schema, json.get("slice"))?,
        structure: structure(json),
    }))
}

fn read_mark(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    InlineMark::from_json(schema, json).map(Step::Mark)
}

fn read_mark_set(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    match json.get("steps") {
        Some(Json::Array(steps)) if steps.iter().all(is_inline_mark) => {
            let steps = steps.iter().map(|step| InlineMark::from_json(schema, step));
            Ok(Step::MarkSet(steps.collect::<Result<_>>()?))
        }
        _ => Err(Error::range("Invalid JSON for MarkSetStep")),
    }
}

fn read_node_mark(
    schema: &Rc<Schema>,
    json: &Json,
    change: MarkChange,
    name: &str,
) -> Result<Step> {
    Ok(Step::NodeMark(NodeMark {
        change,
        pos: position(json, "pos", name)?,
        mark: Mark::from_json(schema, json.get("mark"))?,
    }))
}

fn read_add_node_mark(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    read_node_mark(schema, json, MarkChange::Add, "AddNodeMarkStep")
}

fn read_remove_node_mark(schema: &Rc<Schema>, json: &Json) -> Result<Step> {
    read_node_mark(schema, json, MarkChange::Remove, "RemoveNodeMarkStep")
}

fn attr(json: &Json, name: &str) -> Result<Rc<str>> {
    let attr = json.get_str("attr").ok_or_else(|| invalid(name))?;
    Ok(attr.into())
}

fn value(json: &Json) -> Json {
    json.get("value").cloned().unwrap_or(Json::Null)
}

fn read_attr(_: &Rc<Schema>, json: &Json) -> Result<Step> {
    Ok(Step::Attr {
        pos: position(json, "pos", "AttrStep")?,
        attr: attr(json, "AttrStep")?,
        value: value(json),
    })
}

fn read_doc_attr(_: &Rc<Schema>, json: &Json) -> Result<Step> {
    Ok(Step::DocAttr {
        attr: attr(json, "DocAttrStep")?,
        value: value(json),
    })
}

fn is_inline_mark(json: &Json) -> bool {
    matches!(json.get_str("stepType"), Some("addMark" | "removeMark"))
}

fn map_node_position(pos: usize, mapping: &Mapping) -> Option<usize> {
    let result = mapping.map_result(pos, 1);
    (!result.deleted_after()).then_some(result.pos)
}

/// Replaces the node at `pos` by `updated`, which has no content: the content stays, as the slice is open
/// at its end.
pub(super) fn replace_node(doc: &Node, pos: usize, updated: Node) -> Result<StepResult> {
    let open_end = usize::from(!updated.is_leaf());
    let slice = Slice::new(Fragment::from_node(updated), 0, open_end);
    StepResult::from(doc.replace(pos, pos + 1, &slice))
}
