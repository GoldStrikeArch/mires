use super::commands::{after, anywhere, settle, Choice, Command};
use super::content::Content;
use super::hash::{hash_step, hash_string, mix, mix_size};
use crate::model::{Error, Node, Result};
use crate::transform::{Step, StepMap, Transform};

/// A step with the step that undoes it.
#[derive(Clone)]
pub struct Entry {
    pub step: Step,
    pub inverted: Step,
}

impl Entry {
    fn undo(&self) -> &Step {
        &self.inverted
    }

    pub fn redo(&self) -> &Step {
        &self.step
    }
}

/// An author's copy of the document, with a log of all its steps and a history that can be undone.
pub struct Author {
    pub doc: Node,
    pub cursor: usize,
    anchors: [usize; 4],
    pub log: Vec<Entry>,
    pub done: Vec<Entry>,
    undone: Vec<Entry>,
}

impl Author {
    pub fn new(doc: Node) -> Self {
        Author {
            doc,
            cursor: 0,
            anchors: [0; 4],
            log: Vec::new(),
            done: Vec::new(),
            undone: Vec::new(),
        }
    }

    pub fn steps(&self) -> impl Iterator<Item = &Step> {
        self.log.iter().map(Entry::redo)
    }
}

/// Applies up to `count` entries from the top of the history, and returns them.
pub fn undo(tr: &mut Transform, stack: &[Entry], count: usize) -> Result<Vec<Entry>> {
    replay(tr, stack, count, Entry::undo)
}

fn replay(
    tr: &mut Transform,
    stack: &[Entry],
    count: usize,
    direction: fn(&Entry) -> &Step,
) -> Result<Vec<Entry>> {
    let entries: Vec<Entry> = stack.iter().rev().take(count).cloned().collect();
    for entry in &entries {
        tr.step(direction(entry).clone())?;
    }
    Ok(entries)
}

/// How often an operation was applied, had nothing to do, and was rejected.
pub type Tally = (u32, u32, u32);

#[derive(Clone, Copy)]
enum Operation {
    Command(Command),
    Undo,
    Redo,
}

/// The operations of an edit and their weights, in percent.
const OPERATIONS: [(Operation, u32); 17] = [
    (Operation::Command(Command::Type), 26),
    (Operation::Command(Command::Backspace), 12),
    (Operation::Command(Command::DeleteRange), 6),
    (Operation::Command(Command::ToggleMark), 10),
    (Operation::Command(Command::Split), 8),
    (Operation::Command(Command::Join), 6),
    (Operation::Command(Command::Wrap), 5),
    (Operation::Command(Command::Lift), 5),
    (Operation::Command(Command::SetBlockType), 5),
    (Operation::Command(Command::Paste), 5),
    (Operation::Command(Command::InsertNode), 3),
    (Operation::Command(Command::SetAttrs), 3),
    (Operation::Command(Command::NodeMark), 1),
    (Operation::Command(Command::Move), 1),
    (Operation::Command(Command::Raw), 2),
    (Operation::Undo, 1),
    (Operation::Redo, 1),
];

/// Makes random edits, and keeps the running hash and the counts.
pub struct Editing {
    pub content: Content,
    pub hash: i32,
    pub tallies: Vec<Tally>,
    pub rejections: Vec<String>,
}

impl Editing {
    pub fn new(content: Content) -> Self {
        Editing {
            content,
            hash: 0,
            tallies: vec![(0, 0, 0); OPERATIONS.len()],
            rejections: Vec::new(),
        }
    }

    pub fn edit(&mut self, author: &mut Author) -> Result<()> {
        let random = &mut self.content.random;
        let mut roll = random.below(100);
        let mut index = 0;
        while roll >= OPERATIONS[index].1 {
            roll -= OPERATIONS[index].1;
            index += 1;
        }
        let (jump, at, span, far) = (random.next(), random.next(), random.next(), random.next());
        let pick = random.below(0x10000);
        let doc = &author.doc;
        let from = if jump < 0.2 {
            anywhere(doc, at)?
        } else {
            let near = (author.cursor + (at * 41.0) as usize).saturating_sub(20);
            settle(doc, near.min(doc.content().size()))?
        };
        let choice = Choice {
            from,
            to: after(doc, from, span * span * 24.0)?,
            span,
            far,
            pick,
        };
        let tally = match self.run(OPERATIONS[index].0, author, &choice) {
            Ok(true) => &mut self.tallies[index].0,
            Ok(false) => &mut self.tallies[index].1,
            Err(error) => {
                self.reject(&error);
                &mut self.tallies[index].2
            }
        };
        *tally += 1;
        Ok(())
    }

    fn reject(&mut self, error: &Error) {
        let message = error.to_string();
        self.hash = hash_string(self.hash, &message);
        self.rejections.push(message);
    }

    /// Runs an operation, and returns whether it did anything.
    fn run(&mut self, operation: Operation, author: &mut Author, choice: &Choice) -> Result<bool> {
        let mut tr = Transform::new(author.doc.clone());
        let count = 1 + choice.pick as usize % 16;
        let command = match operation {
            Operation::Command(command) => command,
            Operation::Undo => {
                let entries = replay(&mut tr, &author.done, count, Entry::undo)?;
                self.commit(author, &tr, choice.from)?;
                author.done.truncate(author.done.len() - entries.len());
                let applied = !entries.is_empty();
                author.undone.extend(entries);
                return Ok(applied);
            }
            Operation::Redo => {
                let entries = replay(&mut tr, &author.undone, count, Entry::redo)?;
                self.commit(author, &tr, choice.from)?;
                author.undone.truncate(author.undone.len() - entries.len());
                let applied = !entries.is_empty();
                author.done.extend(entries);
                return Ok(applied);
            }
        };
        command.run(&mut self.content, &mut tr, choice)?;
        if tr.doc_changed() {
            let entries = self.commit(author, &tr, choice.from)?;
            author.done.extend(entries);
            author.undone.clear();
        }
        Ok(tr.doc_changed())
    }

    fn commit(&mut self, author: &mut Author, tr: &Transform, from: usize) -> Result<Vec<Entry>> {
        let range = tr.changed_range();
        if let Some((from, to)) = range {
            validate(tr.doc(), from, to)?;
        }
        let steps = tr.steps().iter().zip(tr.docs());
        let entries = steps.map(|(step, doc)| {
            Ok(Entry {
                step: step.clone(),
                inverted: step.invert(doc)?,
            })
        });
        let entries = entries.collect::<Result<Vec<_>>>()?;
        let mut hash = self.hash;
        for entry in &entries {
            hash = hash_step(hash_step(hash, &entry.step), &entry.inverted);
        }
        author.log.extend_from_slice(&entries);
        let maps = tr.mapping().maps().iter();
        for range in maps
            .fold(StepMap::default(), |all, map| all.compose(map))
            .ranges()
        {
            hash = mix_size(mix_size(hash, range.old_start), range.old_end);
            hash = mix_size(mix_size(hash, range.new_start), range.new_end);
        }
        for (index, anchor) in author.anchors.iter_mut().enumerate() {
            let assoc = if index % 2 == 1 { 1 } else { -1 };
            let result = tr.mapping().map_result(*anchor, assoc);
            let flags = i32::from(result.deleted())
                + 2 * i32::from(result.deleted_before())
                + 4 * i32::from(result.deleted_after())
                + 8 * i32::from(result.deleted_across());
            hash = mix(mix_size(hash, result.pos), flags);
            *anchor = if result.deleted() { from } else { result.pos };
        }
        author.cursor = range.map_or(from, |(_, to)| to);
        hash = mix_size(hash, tr.mapping().invert().map(author.cursor, -1));
        self.hash = mix_size(hash, tr.doc().content().size());
        author.doc = tr.doc().clone();
        Ok(entries)
    }
}

/// Checks the content of the nodes in a range. The library checks the nodes along the edges of a
/// replacement only: when it closes an open node of a slice, the result can have invalid content, and
/// undoing that step would fail later.
fn validate(doc: &Node, from: usize, to: usize) -> Result<()> {
    let mut result = Ok(());
    doc.nodes_between(from, to, &mut |node, _, _| {
        if result.is_ok() {
            result = node.schema().check_content(node.type_id(), node.content());
        }
        result.is_ok()
    });
    result
}
