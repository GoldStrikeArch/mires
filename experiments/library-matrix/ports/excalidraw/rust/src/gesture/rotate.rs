//! The rotation in element/resizeElements.ts.

use std::f64::consts::PI;
use std::rc::Rc;

use super::resize::Options;
use crate::element::{Element, ElementMap, Update};
use crate::geometry::{normalize_angle, Point};
use crate::scene::Scene;

const DISCRETE_STEP: f64 = PI / 12.0;

fn angle_to(pointer: Point, center: Point, options: Options) -> f64 {
    let angle = 5.0 * PI / 2.0 + (pointer.y - center.y).atan2(pointer.x - center.x);
    if options.discrete_angle {
        let angle = angle + DISCRETE_STEP / 2.0;
        angle - angle % DISCRETE_STEP
    } else {
        angle
    }
}

fn coords_center(element: &Element) -> Point {
    let coords = element.coords();
    coords.top_left().center(coords.bottom_right())
}

pub fn rotate(
    scene: &mut Scene,
    elements: &[Rc<Element>],
    originals: &ElementMap,
    pointer: Point,
    center: Point,
    options: Options,
) {
    if let [element] = elements {
        let angle = angle_to(pointer, coords_center(element), options);
        let update = Update {
            angle: Some(normalize_angle(angle)),
            ..Update::default()
        };
        scene.mutate(element, update);
        return;
    }
    let center_angle = angle_to(pointer, center, options);
    for element in elements {
        let from = coords_center(element);
        let original_angle = originals
            .get(&element.id)
            .map_or(element.angle.get(), |original| original.angle.get());
        let to = from.rotate(center, center_angle + original_angle - element.angle.get());
        let update = Update {
            x: Some(element.x.get() + (to.x - from.x)),
            y: Some(element.y.get() + (to.y - from.y)),
            angle: Some(normalize_angle(center_angle + original_angle)),
            ..Update::default()
        };
        scene.mutate(element, update);
    }
    scene.trigger_update();
}
