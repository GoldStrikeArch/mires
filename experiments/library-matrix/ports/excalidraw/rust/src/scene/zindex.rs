//! element/zindex.ts: moves the selected elements through the z-order.

use std::ops::Range;
use std::rc::Rc;

use super::selection::Ids;
use super::{elements_in_group, selected_elements, sync_moved};
use crate::element::{map_values, to_map, Element};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Towards the back.
    Left,
    Right,
}

/// The positions of the elements to move, and of deleted elements between two of them.
fn positions_to_move(elements: &[Rc<Element>], to_move: &[Rc<Element>]) -> Vec<usize> {
    let ids = to_map(to_move);
    let mut positions = Vec::new();
    let mut deleted = Vec::new();
    let mut deleted_from = None;
    for (position, element) in elements.iter().enumerate() {
        if ids.contains_key(&element.id) {
            positions.append(&mut deleted);
            positions.push(position);
            deleted_from = Some(position + 1);
        } else if element.is_deleted && deleted_from == Some(position) {
            deleted.push(position);
            deleted_from = Some(position + 1);
        } else {
            deleted.clear();
        }
    }
    positions
}

/// Neighboring positions, as ranges.
fn contiguous_runs(positions: &[usize]) -> Vec<Range<usize>> {
    positions
        .chunk_by(|a, b| a + 1 == *b)
        .map(|run| run[0]..run[run.len() - 1] + 1)
        .collect()
}

fn position_of(elements: &[Rc<Element>], element: &Rc<Element>) -> Option<usize> {
    elements.iter().position(|other| Rc::ptr_eq(other, element))
}

/// The position that a run moves to: past the next visible element, or past its whole group.
fn target_position(
    elements: &[Rc<Element>],
    run: &Range<usize>,
    direction: Direction,
) -> Option<usize> {
    let is_visible = |&position: &usize| !elements[position].is_deleted;
    let candidate = match direction {
        // The first run stays where it is when nothing is before it.
        Direction::Left => (0..=run.start.saturating_sub(1)).rev().find(is_visible),
        Direction::Right => (run.end..elements.len()).find(is_visible),
    }?;
    let Some(group_id) = elements[candidate].group_ids.last() else {
        return Some(candidate);
    };
    let siblings = elements_in_group(elements, group_id);
    let end = match direction {
        Direction::Left => siblings.first(),
        Direction::Right => siblings.last(),
    };
    end.and_then(|element| position_of(elements, element))
}

pub fn move_by_one(
    elements: &[Rc<Element>],
    selected: &Ids,
    direction: Direction,
) -> Vec<Rc<Element>> {
    let positions = positions_to_move(elements, &selected_elements(elements, selected));
    let targets = to_map(positions.iter().map(|&position| &elements[position]));
    let mut runs = contiguous_runs(&positions);
    if direction == Direction::Right {
        runs.reverse();
    }
    let mut elements = elements.to_vec();
    for run in runs {
        let target = target_position(&elements, &run, direction);
        let moving = &elements[run.clone()];
        elements = match (target, direction) {
            (Some(target), Direction::Left) if target != run.start => [
                &elements[..target],
                moving,
                &elements[target..run.start],
                &elements[run.end..],
            ]
            .concat(),
            (Some(target), Direction::Right) => [
                &elements[..run.start],
                &elements[run.end..=target],
                moving,
                &elements[target + 1..],
            ]
            .concat(),
            _ => continue,
        };
    }
    sync_moved(&elements, &targets);
    elements
}

pub fn move_to_end(
    elements: &[Rc<Element>],
    selected: &Ids,
    direction: Direction,
) -> Vec<Rc<Element>> {
    let selected = to_map(&selected_elements(elements, selected));
    let to_move: Vec<_> = elements
        .iter()
        .filter(|element| selected.contains_key(&element.id))
        .cloned()
        .collect();
    let positions = positions_to_move(elements, &to_move);
    let targets = to_map(positions.iter().map(|&position| &elements[position]));
    let range = match (direction, &positions[..]) {
        (_, []) => return elements.to_vec(),
        (Direction::Left, [.., last]) => 0..last + 1,
        (Direction::Right, [first, ..]) => *first..elements.len(),
    };
    let displaced: Vec<_> = range
        .clone()
        .filter(|position| !positions.contains(position))
        .map(|position| Rc::clone(&elements[position]))
        .collect();
    let moving = map_values(&targets);
    let before = &elements[..range.start];
    let after = &elements[range.end..];
    let moved = match direction {
        Direction::Left => [before, &moving, &displaced, after],
        Direction::Right => [before, &displaced, &moving, after],
    }
    .concat();
    sync_moved(&moved, &targets);
    moved
}
