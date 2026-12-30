//! element/dragElements.ts without snapping.

use std::rc::Rc;

use super::with_originals;
use crate::element::{common_bounds, Element, ElementMap, Update};
use crate::geometry::Point;
use crate::scene::Scene;

/// `Math.round`, which rounds a half up where `f64::round` rounds it away from zero.
fn round_half_up(value: f64) -> f64 {
    let floor = value.floor();
    if value - floor >= 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

fn to_grid(value: f64, grid_size: Option<f64>) -> f64 {
    match grid_size {
        Some(size) => round_half_up(value / size) * size,
        None => value,
    }
}

/// Moves the elements by an offset from where the gesture found them.
pub fn drag(
    scene: &mut Scene,
    elements: &[Rc<Element>],
    originals: &ElementMap,
    offset: Point,
    grid_size: Option<f64>,
) {
    let placed = with_originals(elements, originals);
    let bounds = common_bounds(placed.iter().map(|&(_, original)| original));
    let dx = to_grid(bounds.min_x + offset.x, grid_size) - bounds.min_x;
    let dy = to_grid(bounds.min_y + offset.y, grid_size) - bounds.min_y;
    for (element, original) in placed {
        let update = Update {
            x: Some(original.x.get() + dx),
            y: Some(original.y.get() + dy),
            ..Update::default()
        };
        scene.mutate(element, update);
    }
}
