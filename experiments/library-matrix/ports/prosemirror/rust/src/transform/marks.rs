use super::mark_step::push_mark_step;
use super::{InlineMark, MarkChange, ReplaceStep, Step, Transform};
use crate::model::{Fragment, Mark, MarkType, Marks, NodeTypeId, Result, Slice, Text, Whitespace};
use crate::model::{MatchId, Node};

/// A run of nodes with the same mark, which becomes one step.
struct Run {
    step: InlineMark,
    last_node: usize,
}

impl Transform {
    pub fn add_mark(&mut self, from: usize, to: usize, mark: &Mark) -> Result<()> {
        let mut added = Vec::new();
        self.doc()
            .nodes_between(from, to, &mut |node, pos, parent| {
                let allowed = parent.is_some_and(|parent| parent.ty().allows_mark_type(mark.ty.id));
                if node.ty().is_inline() && !mark.is_in_set(node.marks()) && allowed {
                    let step = InlineMark {
                        change: MarkChange::Add,
                        from: pos.max(from),
                        to: (pos + node.node_size()).min(to),
                        mark: mark.clone(),
                    };
                    push_mark_step(step, &mut added);
                }
                true
            });
        added
            .into_iter()
            .try_for_each(|step| self.step(Step::Mark(step)))
    }

    pub fn remove_mark(&mut self, from: usize, to: usize, mark: &Mark) -> Result<()> {
        self.remove_marks(from, to, |other| other == mark)
    }

    pub fn remove_mark_type(&mut self, from: usize, to: usize, ty: &MarkType) -> Result<()> {
        self.remove_marks(from, to, |other| other.ty.id == ty.id)
    }

    /// Removes the marks that match from the inline content of a range.
    pub fn remove_marks(
        &mut self,
        from: usize,
        to: usize,
        matches: impl Fn(&Mark) -> bool,
    ) -> Result<()> {
        let mut runs: Vec<Run> = Vec::new();
        let mut count = 0;
        self.doc().nodes_between(from, to, &mut |node, pos, _| {
            if !node.ty().is_inline() || !node.ty().is_atom() {
                return true;
            }
            count += 1;
            let end = (pos + node.node_size()).min(to);
            for mark in node.marks().iter().filter(|mark| matches(mark)) {
                let continues =
                    |run: &&mut Run| run.last_node + 1 == count && run.step.mark == *mark;
                if let Some(run) = runs.iter_mut().rev().find(continues) {
                    run.step.to = end;
                    run.last_node = count;
                    continue;
                }
                runs.push(Run {
                    step: InlineMark {
                        change: MarkChange::Remove,
                        from: pos.max(from),
                        to: end,
                        mark: mark.clone(),
                    },
                    last_node: count,
                });
            }
            true
        });
        runs.into_iter()
            .try_for_each(|run| self.step(Step::Mark(run.step)))
    }

    /// Removes what a node of type `parent` cannot hold from the node at `pos`. Its content is matched
    /// from the state `start`.
    pub(super) fn clear_incompatible(
        &mut self,
        pos: usize,
        parent: NodeTypeId,
        start: MatchId,
        clear_newlines: bool,
    ) -> Result<()> {
        let node = self.doc().node_at(pos)?.expect("there is a node").clone();
        let schema = node.schema();
        let parent = schema.node_type(parent);
        let mut content = schema.content_match_at(start);
        let mut replacements = Vec::new();
        let mut replace = |from, to, slice| {
            replacements.push(Step::Replace(ReplaceStep {
                from,
                to,
                slice,
                structure: false,
            }));
        };
        let mut current = pos + 1;
        for child in node.content().nodes() {
            let end = current + child.node_size();
            if let Some(next) = content.match_type(child.type_id()) {
                content = next;
                let forbidden = child.marks().iter();
                for mark in forbidden.filter(|mark| !parent.allows_mark_type(mark.ty.id)) {
                    self.step(Step::Mark(InlineMark {
                        change: MarkChange::Remove,
                        from: current,
                        to: end,
                        mark: mark.clone(),
                    }))?;
                }
                let text = child.text();
                let text =
                    text.filter(|_| clear_newlines && parent.whitespace() != Whitespace::Pre);
                let newlines = text.map(newlines).unwrap_or_default();
                if !newlines.is_empty() {
                    let marks: Marks = parent.allowed_marks(child.marks());
                    let space: Node = schema.text(" ".into(), &marks)?;
                    let slice = Slice::closed(Fragment::from_node(space));
                    for (from, to) in newlines {
                        replace(current + from, current + to, slice.clone());
                    }
                }
            } else {
                replace(current, end, Slice::default());
            }
            current = end;
        }
        if !content.valid_end() {
            let fill = content.fill_to_end().expect("content can be completed");
            self.replace(current, current, &Slice::closed(fill))?;
        }
        replacements
            .into_iter()
            .rev()
            .try_for_each(|step| self.step(step))
    }
}

/// The ranges of line breaks in a text, where a carriage return and a newline count as one.
fn newlines(text: &Text) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0;
    let mut previous = None;
    for char in text.as_str().chars() {
        match (char, previous) {
            ('\n', Some('\r')) => {
                if let Some((_, end)) = found.last_mut() {
                    *end += 1;
                }
            }
            ('\n' | '\r', _) => found.push((offset, offset + 1)),
            _ => {}
        }
        offset += char.len_utf16();
        previous = Some(char);
    }
    found
}
