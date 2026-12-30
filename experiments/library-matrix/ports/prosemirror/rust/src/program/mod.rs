//! The seeded program: an author's random editing session, long undo and redo runs, and rounds of
//! collaborative editing.

mod author;
mod collaboration;
mod commands;
mod content;
mod hash;
mod output;
mod probes;
mod random;
mod specs;

use mires::FromJs;

use self::author::{undo, Author, Editing};
use self::collaboration::{collaborate, compress};
use self::content::Content;
use self::output::{describe, difference, json_to_js, steps_to_js, Detail};
use self::probes::{message, probe};
use crate::model::{Node, Result, Schema};
use crate::transform::Transform;

pub use self::output::Output;

#[derive(FromJs)]
pub struct Input {
    seed: i32,
    salt: i32,
    blocks: u32,
    edits: u32,
    undo: usize,
    rounds: u32,
    burst: u32,
    expressions: Vec<String>,
    probe: bool,
    detail: bool,
}

pub fn run(input: &Input) -> Output {
    session(input).expect("only edits are rejected")
}

fn session(input: &Input) -> Result<Output> {
    let schema = Schema::new(specs::nodes(), specs::marks())?;
    let mut content = Content::new(schema.clone(), input.seed, input.salt)?;
    let expressions = input.expressions.iter();
    let expressions = expressions.map(|source| message(schema.describe_expression(source)));
    let expressions = expressions.collect();
    let start = content.document(input.blocks)?;
    let mut phases = vec![describe(&start)?];
    let probes = if input.probe {
        probe(&content, &start)?
    } else {
        Vec::new()
    };

    let mut editing = Editing::new(content);
    let mut author = Author::new(start.clone());
    for _ in 0..input.edits {
        editing.edit(&mut author)?;
    }
    let edited = author.doc.clone();
    phases.push(describe(&edited)?);
    let saved = Node::from_json(&schema, &edited.to_json())?;

    let mut tr = Transform::new(edited.clone());
    let undone = undo(&mut tr, &author.done, input.undo)?;
    let middle = tr.doc().clone();
    phases.push(describe(&middle)?);
    for entry in undone.iter().rev() {
        tr.step(entry.redo().clone())?;
    }
    let redone = tr.doc().clone();

    let mut shared = redone.clone();
    let mut rounds = Vec::new();
    for _ in 0..input.rounds {
        let round = collaborate(&mut editing, &shared, input.burst)?;
        shared = round.doc.clone();
        rounds.push(round);
    }
    let history = compress(author.steps());

    Ok(Output {
        expressions,
        probes,
        phases,
        operations: editing.tallies,
        steps: vec![
            author.log.len(),
            history.len(),
            author.done.len(),
            undone.len(),
        ],
        differences: vec![
            difference(&start, &edited),
            difference(&edited, &middle),
            difference(&edited, &shared),
        ],
        restored: (saved == edited, redone == edited),
        detail: input.detail.then(|| Detail {
            start: json_to_js(&start.to_json()),
            steps: steps_to_js(&history),
            rejections: editing.rejections,
            edited: json_to_js(&edited.to_json()),
            middle: middle.to_string(),
            rebased: rounds
                .iter()
                .map(|round| steps_to_js(&round.rebased))
                .collect(),
            shared: json_to_js(&shared.to_json()),
        }),
        rounds: rounds.iter().map(output::round).collect::<Result<_>>()?,
        hash: editing.hash,
    })
}
