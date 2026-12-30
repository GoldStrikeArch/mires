use crate::model::{Attrs, Fragment, Json, Mark, Node, Slice};
use crate::transform::{InlineMark, Step};

pub fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

/// Mixes in a position, a size or a count.
pub fn mix_size(hash: i32, value: usize) -> i32 {
    mix(hash, value as i32)
}

pub fn hash_string(hash: i32, string: &str) -> i32 {
    string
        .encode_utf16()
        .fold(hash, |hash, unit| mix(hash, i32::from(unit)))
}

fn hash_value(hash: i32, value: &Json) -> i32 {
    match value {
        Json::Number(number) => mix(hash, *number),
        Json::String(string) => hash_string(hash, string),
        _ => mix(hash, 7),
    }
}

fn hash_attrs(hash: i32, attrs: &Attrs) -> i32 {
    attrs.iter().fold(hash, |hash, (name, value)| {
        hash_value(hash_string(hash, name), value)
    })
}

fn hash_mark(hash: i32, mark: &Mark) -> i32 {
    hash_attrs(hash_string(hash, &mark.ty.name), &mark.attrs)
}

pub fn hash_node(hash: i32, node: &Node) -> i32 {
    let hash = hash_attrs(hash_string(hash, &node.ty().name), node.attrs());
    let hash = node.marks().iter().fold(hash, hash_mark);
    match node.text() {
        Some(text) => hash_string(hash, text.as_str()),
        None => hash_fragment(hash, node.content()),
    }
}

fn hash_fragment(hash: i32, fragment: &Fragment) -> i32 {
    let hash = mix_size(hash, fragment.child_count());
    fragment.nodes().iter().fold(hash, hash_node)
}

fn hash_slice(hash: i32, slice: &Slice) -> i32 {
    let hash = hash_fragment(hash, &slice.content);
    mix_size(mix_size(hash, slice.open_start), slice.open_end)
}

fn hash_inline_mark(hash: i32, step: &InlineMark) -> i32 {
    mix_size(mix_size(hash_mark(hash, &step.mark), step.from), step.to)
}

pub fn hash_step(hash: i32, step: &Step) -> i32 {
    let hash = hash_string(hash, step.id());
    let map = step.step_map();
    let hash = map.raw_ranges().iter().fold(hash, |hash, range| {
        mix_size(
            mix_size(mix_size(hash, range.start), range.old_size),
            range.new_size,
        )
    });
    match step {
        Step::Replace(step) => {
            mix_size(mix_size(hash_slice(hash, &step.slice), step.from), step.to)
        }
        Step::ReplaceAround(step) => {
            mix_size(mix_size(hash_slice(hash, &step.slice), step.from), step.to)
        }
        Step::Mark(step) => hash_inline_mark(hash, step),
        Step::MarkSet(steps) => steps.iter().fold(hash, |hash, step| {
            hash_inline_mark(hash_string(hash, step.id()), step)
        }),
        Step::NodeMark(step) => mix_size(hash_mark(hash, &step.mark), step.pos),
        Step::Attr { attr, value, .. } | Step::DocAttr { attr, value } => {
            hash_value(hash_string(hash, attr), value)
        }
    }
}
