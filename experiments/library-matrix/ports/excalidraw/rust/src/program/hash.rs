//! A running hash of the scene.

use std::rc::Rc;

use crate::element::Element;

fn mix(hash: i32, value: i32) -> i32 {
    hash.wrapping_mul(31).wrapping_add(value)
}

fn string(hash: i32, text: &str) -> i32 {
    text.encode_utf16()
        .fold(hash, |hash, unit| mix(hash, i32::from(unit)))
}

fn number(hash: i32, value: f64) -> i32 {
    mix(hash, (value * 256.0).floor() as i32)
}

fn placement(hash: i32, element: &Element) -> i32 {
    let hash = string(hash, &element.id);
    let hash = number(hash, element.x.get());
    let hash = number(hash, element.y.get());
    let hash = number(hash, element.width.get());
    let hash = number(hash, element.height.get());
    let hash = number(hash, element.angle.get());
    mix(hash, element.version.get() as i32)
}

pub fn placements(elements: &[Rc<Element>]) -> i32 {
    elements
        .iter()
        .fold(17, |hash, element| placement(hash, element))
}

pub fn scene(elements: &[Rc<Element>]) -> i32 {
    elements.iter().fold(17, |hash, element| {
        let hash = placement(hash, element);
        let hash = string(hash, element.index().as_deref().unwrap_or(""));
        let hash = mix(hash, element.version_nonce.get());
        let hash = mix(hash, i32::from(element.is_deleted));
        let hash = mix(hash, element.stroke_width as i32);
        let roundness = element.roundness.map_or(0, |roundness| roundness.code());
        let hash = mix(hash, roundness as i32);
        let hash = string(hash, &element.background_color);
        let hash = element
            .group_ids
            .iter()
            .fold(hash, |hash, id| string(hash, id));
        element
            .points()
            .iter()
            .fold(hash, |hash, point| number(number(hash, point.x), point.y))
    })
}
