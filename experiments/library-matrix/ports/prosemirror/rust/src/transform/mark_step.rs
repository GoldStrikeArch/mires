use super::step::{replace_node, StepResult};
use super::Mapping;
use crate::model::{same_set, Error, Fragment, Json, Mark, Marks, Node, Result, Schema, Slice};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkChange {
    Add,
    Remove,
}

/// Changes one mark on the inline content of a range.
#[derive(Clone)]
pub struct InlineMark {
    pub change: MarkChange,
    pub from: usize,
    pub to: usize,
    pub mark: Mark,
}

/// Changes one mark of the node at a position.
#[derive(Clone)]
pub struct NodeMark {
    pub change: MarkChange,
    pub pos: usize,
    pub mark: Mark,
}

/// The fragment with a change made to the marks of all its inline nodes.
fn map_marks(
    fragment: &Fragment,
    parent: &Node,
    change: &dyn Fn(&Node, &Node) -> Marks,
) -> Fragment {
    let map = |node: &Node| {
        let child = if node.content().size() > 0 {
            node.copy(map_marks(node.content(), node, change))
        } else {
            node.clone()
        };
        if child.ty().is_inline() {
            child.mark(change(&child, parent))
        } else {
            child
        }
    };
    Fragment::from_nodes(fragment.nodes().iter().map(map).collect())
}

/// Adds a step, or extends the last one when that makes the same change and ends where this one starts.
pub fn push_mark_step(step: InlineMark, target: &mut Vec<InlineMark>) {
    match target.last_mut() {
        Some(last)
            if last.change == step.change && last.to == step.from && last.mark == step.mark =>
        {
            last.to = step.to;
        }
        _ => target.push(step),
    }
}

impl InlineMark {
    pub fn id(&self) -> &'static str {
        match self.change {
            MarkChange::Add => "addMark",
            MarkChange::Remove => "removeMark",
        }
    }

    pub(super) fn apply(&self, doc: &Node) -> Result<StepResult> {
        let old = doc.slice(self.from, self.to, false)?;
        let content = match self.change {
            MarkChange::Add => {
                let start = doc.resolve(self.from)?;
                let parent = start.node(start.shared_depth(self.to));
                map_marks(&old.content, parent, &|node, parent| {
                    if node.ty().is_atom() && parent.ty().allows_mark_type(self.mark.ty.id) {
                        self.mark.add_to_set(node.marks())
                    } else {
                        node.marks().clone()
                    }
                })
            }
            MarkChange::Remove => map_marks(&old.content, doc, &|node, _| {
                self.mark.remove_from_set(node.marks())
            }),
        };
        let slice = Slice::new(content, old.open_start, old.open_end);
        StepResult::from(doc.replace(self.from, self.to, &slice))
    }

    pub(super) fn invert(&self, doc: &Node) -> Vec<InlineMark> {
        let mut steps = Vec::new();
        doc.nodes_between(self.from, self.to, &mut |node, pos, _| {
            if !node.ty().is_inline() || !node.ty().is_atom() {
                return true;
            }
            let (from, to) = (self.from.max(pos), self.to.min(pos + node.node_size()));
            let mut push = |change, mark: &Mark| {
                let mark = mark.clone();
                let step = InlineMark {
                    change,
                    from,
                    to,
                    mark,
                };
                push_mark_step(step, &mut steps);
            };
            match self.change {
                MarkChange::Add => {
                    let added = self.mark.add_to_set(node.marks());
                    if !same_set(&added, node.marks()) {
                        push(MarkChange::Remove, &self.mark);
                        for mark in node.marks().iter().filter(|mark| !mark.is_in_set(&added)) {
                            push(MarkChange::Add, mark);
                        }
                    }
                }
                MarkChange::Remove => {
                    if self.mark.is_in_set(node.marks()) {
                        push(MarkChange::Add, &self.mark);
                    }
                }
            }
            true
        });
        steps
    }

    pub(super) fn mapped(&self, mapping: &Mapping) -> Option<InlineMark> {
        let from = mapping.map(self.from, 1);
        let to = mapping.map(self.to, -1);
        (from < to).then(|| InlineMark {
            from,
            to,
            ..self.clone()
        })
    }

    pub(super) fn merge(&self, other: &InlineMark) -> Option<InlineMark> {
        let joins = other.change == self.change
            && other.mark == self.mark
            && self.from <= other.to
            && self.to >= other.from;
        joins.then(|| InlineMark {
            from: self.from.min(other.from),
            to: self.to.max(other.to),
            ..self.clone()
        })
    }

    pub(super) fn from_json(schema: &Schema, json: &Json) -> Result<InlineMark> {
        let (change, name) = match json.get_str("stepType") {
            Some("addMark") => (MarkChange::Add, "AddMarkStep"),
            _ => (MarkChange::Remove, "RemoveMarkStep"),
        };
        let position = |field| {
            json.get_size(field)
                .ok_or_else(|| Error::range(format!("Invalid input for {name}.fromJSON")))
        };
        Ok(InlineMark {
            change,
            from: position("from")?,
            to: position("to")?,
            mark: Mark::from_json(schema, json.get("mark"))?,
        })
    }
}

impl NodeMark {
    pub(super) fn id(&self) -> &'static str {
        match self.change {
            MarkChange::Add => "addNodeMark",
            MarkChange::Remove => "removeNodeMark",
        }
    }

    pub(super) fn apply(&self, doc: &Node) -> Result<StepResult> {
        let Some(node) = doc.node_at(self.pos)? else {
            return StepResult::failed("No node at mark step's position");
        };
        let marks = match self.change {
            MarkChange::Add => self.mark.add_to_set(node.marks()),
            MarkChange::Remove => self.mark.remove_from_set(node.marks()),
        };
        let (attrs, content) = (Some(node.attrs()), Fragment::default());
        let updated = node
            .schema()
            .create(node.type_id(), attrs, content, &marks)?;
        replace_node(doc, self.pos, updated)
    }

    pub(super) fn invert(&self, doc: &Node) -> Result<NodeMark> {
        let marks = doc.node_at(self.pos)?.map(|node| node.marks());
        let with = |change, mark: &Mark| NodeMark {
            change,
            pos: self.pos,
            mark: mark.clone(),
        };
        Ok(match (self.change, marks) {
            (MarkChange::Add, Some(marks)) => {
                let added = self.mark.add_to_set(marks);
                if added.len() == marks.len() {
                    let replaced = marks.iter().find(|mark| !mark.is_in_set(&added));
                    with(MarkChange::Add, replaced.unwrap_or(&self.mark))
                } else {
                    with(MarkChange::Remove, &self.mark)
                }
            }
            (MarkChange::Remove, Some(marks)) if self.mark.is_in_set(marks) => {
                with(MarkChange::Add, &self.mark)
            }
            _ => with(MarkChange::Remove, &self.mark),
        })
    }
}
