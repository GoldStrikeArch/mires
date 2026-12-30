//! What a pointer does to the selected elements.

pub mod drag;
pub mod resize;
pub mod resize_many;
pub mod rotate;

use std::rc::Rc;

use crate::element::{Element, ElementMap};

/// The elements with what they were when the gesture began.
fn with_originals<'a>(
    elements: &'a [Rc<Element>],
    originals: &'a ElementMap,
) -> Vec<(&'a Rc<Element>, &'a Rc<Element>)> {
    elements
        .iter()
        .filter_map(|element| Some((element, originals.get(&element.id)?)))
        .collect()
}
