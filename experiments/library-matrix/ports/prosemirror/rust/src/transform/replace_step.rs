use super::step::StepResult;
use super::Mapping;
use crate::model::{Node, Result, Slice};

/// Replaces a range by a slice. With `structure` it fails when it would overwrite content rather than
/// only open and close tokens.
#[derive(Clone)]
pub struct ReplaceStep {
    pub from: usize,
    pub to: usize,
    pub slice: Slice,
    pub structure: bool,
}

/// Replaces a range but keeps the part between `gap_from` and `gap_to`, which moves to `insert` in the
/// slice.
#[derive(Clone)]
pub struct ReplaceAroundStep {
    pub from: usize,
    pub to: usize,
    pub gap_from: usize,
    pub gap_to: usize,
    pub slice: Slice,
    pub insert: usize,
    pub structure: bool,
}

impl ReplaceStep {
    pub(super) fn apply(&self, doc: &Node) -> Result<StepResult> {
        if self.structure && content_between(doc, self.from, self.to)? {
            return StepResult::failed("Structure replace would overwrite content");
        }
        StepResult::from(doc.replace(self.from, self.to, &self.slice))
    }

    pub(super) fn mapped(&self, mapping: &Mapping) -> Option<ReplaceStep> {
        let to = mapping.map_result(self.to, -1);
        let from = mapping.map_result(self.from, 1);
        if from.deleted_across() && to.deleted_across() {
            return None;
        }
        Some(ReplaceStep {
            from: from.pos,
            to: from.pos.max(to.pos),
            slice: self.slice.clone(),
            structure: self.structure,
        })
    }

    pub(super) fn merge(&self, other: &ReplaceStep) -> Option<ReplaceStep> {
        if self.structure || other.structure {
            return None;
        }
        let join = |before: &Slice, after: &Slice| {
            if before.size() + after.size() == 0 {
                Slice::default()
            } else {
                let content = before.content.append(&after.content);
                Slice::new(content, before.open_start, after.open_end)
            }
        };
        let (slice, more) = (&self.slice, &other.slice);
        if self.from + slice.size() == other.from && slice.open_end == 0 && more.open_start == 0 {
            Some(ReplaceStep {
                from: self.from,
                to: self.to + (other.to - other.from),
                slice: join(slice, more),
                structure: false,
            })
        } else if other.to == self.from && slice.open_start == 0 && more.open_end == 0 {
            Some(ReplaceStep {
                from: other.from,
                to: self.to,
                slice: join(more, slice),
                structure: false,
            })
        } else {
            None
        }
    }
}

impl ReplaceAroundStep {
    pub(super) fn apply(&self, doc: &Node) -> Result<StepResult> {
        if self.structure
            && (content_between(doc, self.from, self.gap_from)?
                || content_between(doc, self.gap_to, self.to)?)
        {
            return StepResult::failed("Structure gap-replace would overwrite content");
        }
        let gap = doc.slice(self.gap_from, self.gap_to, false)?;
        if gap.open_start > 0 || gap.open_end > 0 {
            return StepResult::failed("Gap is not a flat range");
        }
        match self.slice.insert_at(self.insert, &gap.content)? {
            Some(inserted) => StepResult::from(doc.replace(self.from, self.to, &inserted)),
            None => StepResult::failed("Content does not fit in gap"),
        }
    }

    pub(super) fn invert(&self, doc: &Node) -> Result<ReplaceAroundStep> {
        let gap = self.gap_to - self.gap_from;
        let slice = doc.slice(self.from, self.to, false)?;
        Ok(ReplaceAroundStep {
            from: self.from,
            to: self.from + self.slice.size() + gap,
            gap_from: self.from + self.insert,
            gap_to: self.from + self.insert + gap,
            slice: slice.remove_between(self.gap_from - self.from, self.gap_to - self.from)?,
            insert: self.gap_from - self.from,
            structure: self.structure,
        })
    }

    pub(super) fn mapped(&self, mapping: &Mapping) -> Option<ReplaceAroundStep> {
        let from = mapping.map_result(self.from, 1);
        let to = mapping.map_result(self.to, -1);
        let gap_from = if self.from == self.gap_from {
            from.pos
        } else {
            mapping.map(self.gap_from, -1)
        };
        let gap_to = if self.to == self.gap_to {
            to.pos
        } else {
            mapping.map(self.gap_to, 1)
        };
        let deleted = from.deleted_across() && to.deleted_across();
        if deleted || gap_from < from.pos || gap_to > to.pos || gap_from > gap_to {
            return None;
        }
        Some(ReplaceAroundStep {
            from: from.pos,
            to: to.pos,
            gap_from,
            gap_to,
            slice: self.slice.clone(),
            insert: self.insert,
            structure: self.structure,
        })
    }
}

/// Whether there is more than closing and opening tokens between two positions.
fn content_between(doc: &Node, from: usize, to: usize) -> Result<bool> {
    let start = doc.resolve(from)?;
    let mut distance = to - from;
    let mut depth = start.depth();
    while distance > 0 && depth > 0 && start.index_after(depth) == start.node(depth).child_count() {
        depth -= 1;
        distance -= 1;
    }
    if distance == 0 {
        return Ok(false);
    }
    let mut next = start.node(depth).maybe_child(start.index_after(depth));
    for _ in 0..distance {
        match next {
            Some(node) if !node.is_leaf() => next = node.content().first_child(),
            _ => return Ok(true),
        }
    }
    Ok(false)
}
