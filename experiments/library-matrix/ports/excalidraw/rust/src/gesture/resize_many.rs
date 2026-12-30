//! The other half of element/resizeElements.ts: resizes a whole selection.

use std::rc::Rc;

use super::resize::{rescaled_points, resize_one, Handle, Options};
use super::with_originals;
use crate::element::{common_bounds, Element, ElementMap, Update};
use crate::geometry::{normalize_angle, sign, Bounds, Point};
use crate::scene::Scene;

/// The point on the other side of the selection, which does not move.
fn fixed_point(bounds: Bounds, handle: Handle, options: Options) -> Point {
    if options.from_center {
        return bounds.top_left().center(bounds.bottom_right());
    }
    let center = bounds.center();
    Point {
        x: if handle.moves_east() {
            bounds.min_x
        } else if handle.moves_west() {
            bounds.max_x
        } else {
            center.x
        },
        y: if handle.moves_south() {
            bounds.min_y
        } else if handle.moves_north() {
            bounds.max_y
        } else {
            center.y
        },
    }
}

/// The size of the whole selection under the pointer.
fn size_at_pointer(
    bounds: Bounds,
    handle: Handle,
    pointer: Point,
    anchor: Point,
    options: Options,
) -> (f64, f64) {
    let (width, height) = (bounds.width(), bounds.height());
    let factor = if options.from_center { 2.0 } else { 1.0 };
    let reach = pointer - anchor;
    if options.keep_ratio {
        let scale = (reach.x.abs() / width).max(reach.y.abs() / height) * factor;
        return (
            width * scale * sign(reach.x),
            height * scale * sign(reach.y),
        );
    }
    (
        if handle.is_horizontal() {
            reach.x.abs() * factor
        } else {
            width
        },
        if handle.is_vertical() {
            reach.y.abs() * factor
        } else {
            height
        },
    )
}

fn resize_many(
    scene: &mut Scene,
    elements: &[Rc<Element>],
    originals: &ElementMap,
    handle: Handle,
    pointer: Point,
    options: Options,
) {
    let targets = with_originals(elements, originals);
    let bounds = common_bounds(targets.iter().map(|&(_, original)| original));
    let anchor = fixed_point(bounds, handle, options);
    let (mut next_width, next_height) = size_at_pointer(bounds, handle, pointer, anchor, options);
    if next_width == 0.0 || next_height == 0.0 {
        return;
    }
    let (width, height) = (bounds.width(), bounds.height());
    if options.keep_ratio && (next_width / next_height - width / height).abs() > 0.001 {
        next_width = next_height * (width / height);
    }
    let ratio_x = next_width.abs() / width;
    let ratio_y = next_height.abs() / height;
    let keeps_ratio = options.keep_ratio
        || targets
            .iter()
            .any(|(latest, _)| latest.angle.get() != 0.0 || !latest.group_ids.is_empty());
    let (scale_x, scale_y) = if keeps_ratio {
        let scale = if handle.is_corner() {
            ratio_x.max(ratio_y)
        } else if handle.is_horizontal() {
            ratio_x
        } else {
            ratio_y
        };
        (scale, scale)
    } else {
        (
            if handle.is_horizontal() { ratio_x } else { 1.0 },
            if handle.is_vertical() { ratio_y } else { 1.0 },
        )
    };
    let flip_x = (handle.moves_east() && pointer.x < anchor.x)
        || (handle.moves_west() && pointer.x > anchor.x);
    let flip_y = (handle.moves_south() && pointer.y < anchor.y)
        || (handle.moves_north() && pointer.y > anchor.y);
    let factor_x = if flip_x { -1.0 } else { 1.0 };
    let factor_y = if flip_y { -1.0 } else { 1.0 };
    let updates: Vec<_> = targets
        .iter()
        .map(|&(latest, original)| {
            let width = original.width.get() * scale_x;
            let height = original.height.get() * scale_y;
            let has_points = original.has_points();
            // A box has its position at the other corner once it is mirrored.
            let shift_x = if flip_x && !has_points { width } else { 0.0 };
            let shift_y = if flip_y && !has_points { height } else { 0.0 };
            let offset = original.position() - anchor;
            let points = has_points.then(|| {
                let size = (width * factor_x, height * factor_y);
                Rc::new(rescaled_points(original, size, false))
            });
            let update = Update {
                x: Some(anchor.x + factor_x * (offset.x * scale_x + shift_x)),
                y: Some(anchor.y + factor_y * (offset.y * scale_y + shift_y)),
                width: Some(width),
                height: Some(height),
                angle: Some(normalize_angle(original.angle.get() * factor_x * factor_y)),
                points,
                ..Update::default()
            };
            (latest, update)
        })
        .collect();
    for (latest, update) in updates {
        scene.mutate(latest, update);
    }
    scene.trigger_update();
}

pub fn resize(
    scene: &mut Scene,
    elements: &[Rc<Element>],
    originals: &ElementMap,
    handle: Handle,
    pointer: Point,
    options: Options,
) {
    if let [latest] = elements {
        if let Some(original) = originals.get(&latest.id) {
            resize_one(scene, latest, original, handle, pointer, options);
        }
    } else {
        resize_many(scene, elements, originals, handle, pointer, options);
    }
}
