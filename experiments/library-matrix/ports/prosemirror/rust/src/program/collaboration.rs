use super::author::{Author, Editing, Entry};
use super::hash::hash_step;
use crate::model::{Node, Result};
use crate::transform::{Step, Transform};

/// Merges the steps that can be merged with the one before them.
pub fn compress<'a>(steps: impl Iterator<Item = &'a Step>) -> Vec<Step> {
    let mut result: Vec<Step> = Vec::new();
    for step in steps {
        match result.last().and_then(|last| last.merge(step)) {
            Some(merged) => *result.last_mut().expect("it was merged") = merged,
            None => result.push(step.clone()),
        }
    }
    result
}

/// Moves the steps of one author over those of another, as prosemirror-collab does: undo them, apply the
/// other steps, and apply what is left of them after mapping. A step mirrors the map that undid it.
fn rebase(entries: &[Entry], over: Vec<Step>, tr: &mut Transform) -> Result<Vec<Step>> {
    for entry in entries.iter().rev() {
        tr.step(entry.inverted.clone())?;
    }
    for step in over {
        tr.step(step)?;
    }
    let mut result = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let map_from = entries.len() - index;
        let Some(mapped) = entry.step.mapped(&tr.mapping().slice(map_from)) else {
            continue;
        };
        if tr.maybe_step(mapped.clone())? {
            tr.set_mirror(map_from - 1, tr.steps().len() - 1);
            result.push(mapped);
        }
    }
    Ok(result)
}

/// What one round of concurrent editing did.
pub struct Round {
    /// The steps of the first author, before and after merging them.
    pub first: usize,
    pub sent: usize,
    pub second: usize,
    pub rebased: Vec<Step>,
    pub cursor: usize,
    pub doc: Node,
    pub equal: bool,
}

/// Two authors edit the same document, and the second one's steps are rebased over the first one's.
pub fn collaborate(editing: &mut Editing, base: &Node, burst: u32) -> Result<Round> {
    let mut first = Author::new(base.clone());
    let mut second = Author::new(base.clone());
    for author in [&mut first, &mut second] {
        for _ in 0..burst {
            editing.edit(author)?;
        }
    }
    let schema = base.schema();
    let sent = compress(first.steps());
    let sent = sent
        .iter()
        .map(|step| Step::from_json(schema, &step.to_json()));
    let sent = sent.collect::<Result<Vec<_>>>()?;
    let sent_count = sent.len();
    let mut tr = Transform::new(second.doc);
    let rebased = rebase(&second.log, sent, &mut tr)?;
    editing.hash = rebased.iter().fold(editing.hash, hash_step);
    let mut received = Transform::new(first.doc);
    for step in &rebased {
        received.step(step.clone())?;
    }
    Ok(Round {
        first: first.log.len(),
        sent: sent_count,
        second: second.log.len(),
        rebased,
        cursor: tr.mapping().map(second.cursor, 1),
        equal: received.doc() == tr.doc(),
        doc: tr.doc().clone(),
    })
}
