//! element/fractionalIndex.ts: keeps the index of every element in line with the array order.

use std::cell::Ref;
use std::cmp::Ordering;
use std::rc::Rc;

use mires::collections::HashMap;

use super::order_key::{many_between, InvalidKey};
use crate::element::{Element, ElementMap, Update};

type Index<'a> = Option<Ref<'a, str>>;

/// Elements without a valid index, and the positions of the elements that bound them. `None` is
/// before the first element.
struct Gap {
    lower: Option<usize>,
    positions: Vec<usize>,
    upper: usize,
}

/// New indices by element id, with the element.
type Indices<'a> = HashMap<String, (&'a Rc<Element>, String)>;

fn index_at(elements: &[Rc<Element>], position: Option<usize>) -> Index<'_> {
    elements.get(position?)?.index()
}

fn is_valid(index: &Index, predecessor: &Index, successor: &Index) -> bool {
    match (index, predecessor, successor) {
        (None, _, _) => false,
        (Some(index), Some(predecessor), Some(successor)) => {
            **predecessor < **index && **index < **successor
        }
        (Some(index), None, Some(successor)) => **index < **successor,
        (Some(index), Some(predecessor), None) => **predecessor < **index,
        (Some(_), None, None) => true,
    }
}

/// Is `candidate` a tighter lower bound, or a later upper bound?
fn is_beyond(candidate: &Index, bound: &Index) -> bool {
    match (candidate, bound) {
        (Some(_), None) => true,
        (Some(candidate), Some(bound)) => **candidate > **bound,
        (None, _) => false,
    }
}

fn moved_gaps(elements: &[Rc<Element>], moved: &ElementMap) -> Vec<Gap> {
    let is_moved = |position: usize| {
        elements
            .get(position)
            .is_some_and(|element| moved.contains_key(&element.id))
    };
    let mut gaps = Vec::new();
    let mut position = 0;
    while position < elements.len() {
        if !is_moved(position) {
            position += 1;
            continue;
        }
        let start = position;
        while is_moved(position) {
            position += 1;
        }
        gaps.push(Gap {
            lower: start.checked_sub(1),
            positions: (start..position).collect(),
            upper: position,
        });
    }
    gaps
}

/// The index that bounds a gap, and where it is. The search for the next one starts there.
type Bound<'a> = (Index<'a>, Option<usize>);

fn lower_bound(elements: &[Rc<Element>], last: Option<usize>, position: usize) -> Bound<'_> {
    let bound = index_at(elements, last);
    let candidate = index_at(elements, position.checked_sub(1));
    if is_beyond(&candidate, &bound) {
        (candidate, position.checked_sub(1))
    } else {
        (bound, last)
    }
}

fn upper_bound(elements: &[Rc<Element>], last: usize, position: usize) -> (Index<'_>, usize) {
    let bound = index_at(elements, Some(last));
    if bound.is_some() && position < last {
        return (bound, last);
    }
    for next in last + 1..elements.len() {
        let candidate = index_at(elements, Some(next));
        if is_beyond(&candidate, &bound) {
            return (candidate, next);
        }
    }
    (None, elements.len().max(last + 1))
}

fn invalid_gaps(elements: &[Rc<Element>]) -> Vec<Gap> {
    let (mut lower, mut upper) = (None, 0);
    let mut gaps = Vec::new();
    let mut position = 0;
    while position < elements.len() {
        let (predecessor, first) = lower_bound(elements, lower, position);
        let (successor, last) = upper_bound(elements, upper, position);
        (lower, upper) = (first, last);
        let start = position;
        position += 1;
        if is_valid(&elements[start].index(), &predecessor, &successor) {
            continue;
        }
        while position < elements.len() {
            let (predecessor, next_lower) = lower_bound(elements, lower, position);
            let (successor, next_upper) = upper_bound(elements, upper, position);
            if is_valid(&elements[position].index(), &predecessor, &successor) {
                break;
            }
            (lower, upper) = (next_lower, next_upper);
            position += 1;
        }
        gaps.push(Gap {
            lower: first,
            positions: (start..position).collect(),
            upper,
        });
    }
    gaps
}

/// New indices for the elements in the gaps, in the order of the gaps.
fn generate<'a>(elements: &'a [Rc<Element>], gaps: &[Gap]) -> Result<Indices<'a>, InvalidKey> {
    let mut indices = HashMap::new();
    for gap in gaps {
        let keys = many_between(
            index_at(elements, gap.lower).as_deref(),
            index_at(elements, Some(gap.upper)).as_deref(),
            gap.positions.len(),
        )?;
        for (&position, key) in gap.positions.iter().zip(keys) {
            let element = &elements[position];
            indices.insert(element.id.clone(), (element, key));
        }
    }
    Ok(indices)
}

fn assign(indices: Indices) {
    for (element, index) in indices.values() {
        element.mutate(Update {
            index: Some(index.clone()),
            ..Update::default()
        });
    }
}

/// Gives a new index to every element whose index does not fit its position.
pub fn sync_invalid(elements: &[Rc<Element>]) {
    let indices = generate(elements, &invalid_gaps(elements));
    assign(indices.expect("the bounds of an invalid gap are in order"));
}

fn are_valid(elements: &[Rc<Element>]) -> bool {
    elements.iter().enumerate().all(|(position, element)| {
        is_valid(
            &element.index(),
            &index_at(elements, position.checked_sub(1)),
            &index_at(elements, Some(position + 1)),
        )
    })
}

fn generate_moved<'a>(elements: &'a [Rc<Element>], moved: &ElementMap) -> Option<Indices<'a>> {
    let indices = generate(elements, &moved_gaps(elements, moved)).ok()?;
    let candidates: Vec<_> = elements
        .iter()
        .map(|element| match indices.get(&element.id) {
            Some((_, index)) => Rc::new(element.with_index(index.clone())),
            None => Rc::clone(element),
        })
        .collect();
    are_valid(&candidates).then_some(indices)
}

/// Gives new indices to the moved elements only; to every wrong one if that is not enough.
pub fn sync_moved(elements: &[Rc<Element>], moved: &ElementMap) {
    match generate_moved(elements, moved) {
        Some(indices) => assign(indices),
        None => sync_invalid(elements),
    }
}

pub fn compare_by_index(a: &Rc<Element>, b: &Rc<Element>) -> Ordering {
    match (a.index(), b.index()) {
        (Some(x), Some(y)) if *x != *y => x.cmp(&y),
        _ if a.id < b.id => Ordering::Less,
        _ => Ordering::Greater,
    }
}
