//! Document changes: a port of prosemirror-transform.

mod fitter;
mod mapping;
mod mark_step;
mod marks;
mod range;
mod replace_step;
mod step;
mod step_map;
mod structure;

use crate::model::{Error, Fragment, Json, Mark, MarkType, Node, Result, Slice};

pub use mapping::Mapping;
pub use mark_step::{InlineMark, MarkChange, NodeMark};
pub use replace_step::{ReplaceAroundStep, ReplaceStep};
pub use step::{Step, StepResult};
pub use step_map::StepMap;
pub use structure::{
    can_join, can_split, drop_point, find_wrapping, join_point, lift_target, NodeSpecifier,
};

/// A document with the steps that made it from an earlier one.
pub struct Transform {
    doc: Node,
    steps: Vec<Step>,
    /// The documents before each step.
    docs: Vec<Node>,
    mapping: Mapping,
}

impl Transform {
    pub fn new(doc: Node) -> Self {
        Transform {
            doc,
            steps: Vec::new(),
            docs: Vec::new(),
            mapping: Mapping::default(),
        }
    }

    pub fn doc(&self) -> &Node {
        &self.doc
    }

    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub fn docs(&self) -> &[Node] {
        &self.docs
    }

    pub fn mapping(&self) -> &Mapping {
        &self.mapping
    }

    /// Records that the map at `index` undoes the one at `mirror`.
    pub fn set_mirror(&mut self, index: usize, mirror: usize) {
        self.mapping.set_mirror(index, mirror);
    }

    pub fn doc_changed(&self) -> bool {
        !self.steps.is_empty()
    }

    /// Applies a step that must not fail.
    pub fn step(&mut self, step: Step) -> Result<()> {
        match step.apply(&self.doc)? {
            StepResult::Applied(doc) => {
                self.add_step(step, doc);
                Ok(())
            }
            StepResult::Failed(message) => Err(Error::Transform(message)),
        }
    }

    /// Applies a step if it does not fail, and returns whether it was applied.
    pub fn maybe_step(&mut self, step: Step) -> Result<bool> {
        match step.apply(&self.doc)? {
            StepResult::Applied(doc) => {
                self.add_step(step, doc);
                Ok(true)
            }
            StepResult::Failed(_) => Ok(false),
        }
    }

    fn add_step(&mut self, step: Step, doc: Node) {
        self.docs.push(std::mem::replace(&mut self.doc, doc));
        self.mapping.append_map(step.step_map(), None);
        self.steps.push(step);
    }

    /// The smallest range of the current document that covers all changes.
    pub fn changed_range(&self) -> Option<(usize, usize)> {
        let mut changed: Option<(usize, usize)> = None;
        for map in self.mapping.maps() {
            changed = changed.map(|(from, to)| (map.map(from, 1), map.map(to, -1)));
            for range in map.ranges() {
                let (from, to) = changed.unwrap_or((range.new_start, range.new_end));
                changed = Some((from.min(range.new_start), to.max(range.new_end)));
            }
        }
        changed
    }

    pub fn replace(&mut self, from: usize, to: usize, slice: &Slice) -> Result<()> {
        match fitter::replace_step(&self.doc, from, to, slice)? {
            Some(step) => self.step(step),
            None => Ok(()),
        }
    }

    pub fn replace_with(&mut self, from: usize, to: usize, node: Node) -> Result<()> {
        self.replace(from, to, &Slice::closed(Fragment::from_node(node)))
    }

    pub fn delete(&mut self, from: usize, to: usize) -> Result<()> {
        self.replace(from, to, &Slice::default())
    }

    pub fn insert(&mut self, pos: usize, node: Node) -> Result<()> {
        self.replace_with(pos, pos, node)
    }

    pub fn set_node_attribute(&mut self, pos: usize, attr: &str, value: Json) -> Result<()> {
        let attr = attr.into();
        self.step(Step::Attr { pos, attr, value })
    }

    pub fn set_doc_attribute(&mut self, attr: &str, value: Json) -> Result<()> {
        let attr = attr.into();
        self.step(Step::DocAttr { attr, value })
    }

    pub fn add_node_mark(&mut self, pos: usize, mark: Mark) -> Result<()> {
        self.step(Step::NodeMark(NodeMark {
            change: MarkChange::Add,
            pos,
            mark,
        }))
    }

    fn remove_node_marks(&mut self, pos: usize, matches: impl Fn(&Mark) -> bool) -> Result<()> {
        let node = self.doc.node_at(pos)?;
        let node = node.ok_or_else(|| Error::range(format!("No node at position {pos}")))?;
        let found = node.marks().iter().filter(|mark| matches(mark));
        let found: Vec<Mark> = found.rev().cloned().collect();
        found.into_iter().try_for_each(|mark| {
            self.step(Step::NodeMark(NodeMark {
                change: MarkChange::Remove,
                pos,
                mark,
            }))
        })
    }

    pub fn remove_node_mark(&mut self, pos: usize, mark: &Mark) -> Result<()> {
        self.remove_node_marks(pos, |other| other == mark)
    }

    pub fn remove_node_mark_type(&mut self, pos: usize, ty: &MarkType) -> Result<()> {
        self.remove_node_marks(pos, |other| other.ty.id == ty.id)
    }
}
