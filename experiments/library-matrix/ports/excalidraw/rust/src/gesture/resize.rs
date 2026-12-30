//! The single-element half of element/resizeElements.ts.

use std::rc::Rc;

use crate::element::{curve_bounds, rough, rough_options, Element, Kind, Update};
use crate::geometry::{sign, Bounds, Point};
use crate::scene::Scene;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Handle {
    N,
    S,
    E,
    W,
    Ne,
    Nw,
    Se,
    Sw,
}

impl Handle {
    pub fn moves_east(self) -> bool {
        matches!(self, Handle::E | Handle::Ne | Handle::Se)
    }

    pub fn moves_west(self) -> bool {
        matches!(self, Handle::W | Handle::Nw | Handle::Sw)
    }

    pub fn moves_north(self) -> bool {
        matches!(self, Handle::N | Handle::Ne | Handle::Nw)
    }

    pub fn moves_south(self) -> bool {
        matches!(self, Handle::S | Handle::Se | Handle::Sw)
    }

    pub fn is_horizontal(self) -> bool {
        self.moves_east() || self.moves_west()
    }

    pub fn is_vertical(self) -> bool {
        self.moves_north() || self.moves_south()
    }

    pub fn is_corner(self) -> bool {
        self.is_horizontal() && self.is_vertical()
    }
}

/// The modifier keys.
#[derive(Clone, Copy)]
pub struct Options {
    pub discrete_angle: bool,
    pub from_center: bool,
    pub keep_ratio: bool,
}

fn rescale(
    points: &[Point],
    size: f64,
    normalize: bool,
    get: impl Fn(Point) -> f64,
    set: impl Fn(Point, f64) -> Point,
) -> Vec<Point> {
    let coordinates = || points.iter().map(|&point| get(point));
    let least = coordinates().fold(f64::INFINITY, f64::min);
    let extent = coordinates().fold(f64::NEG_INFINITY, f64::max) - least;
    let scale = if extent == 0.0 { 1.0 } else { size / extent };
    let mut next_least = f64::INFINITY;
    let scaled: Vec<Point> = points
        .iter()
        .map(|&point| {
            let value = get(point) * scale;
            if value < next_least {
                next_least = value;
            }
            set(point, value)
        })
        .collect();
    // Lines of two points stay where they are.
    if !normalize || scaled.len() == 2 {
        return scaled;
    }
    let translation = least - next_least;
    scaled
        .into_iter()
        .map(|point| set(point, get(point) + translation))
        .collect()
}

pub fn rescaled_points(element: &Element, size: (f64, f64), normalize: bool) -> Vec<Point> {
    let points = element.points();
    let points = rescale(&points, size.1, normalize, |p| p.y, |p, y| Point { y, ..p });
    rescale(&points, size.0, normalize, |p| p.x, |p, x| Point { x, ..p })
}

/// The bounds that an element would have with another size, without its rotation.
fn resized_coords(element: &Element, size: (f64, f64)) -> Bounds {
    let Point { x, y } = element.position();
    if !element.has_points() {
        return Bounds {
            min_x: x,
            min_y: y,
            max_x: x + size.0,
            max_y: y + size.1,
        };
    }
    let points = rescaled_points(element, size, true);
    let bounds = if element.kind == Kind::Freedraw {
        Bounds::of_points(points)
    } else {
        let options = rough_options(element);
        let drawing = if element.roundness.is_none() {
            rough::linear_path(&points, &options)
        } else {
            rough::curve(&points, &options)
        };
        curve_bounds(&rough::path_ops(drawing), |point| point)
    };
    bounds.translate(x, y)
}

enum Anchor {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Center,
    EastSide,
    WestSide,
    NorthSide,
    SouthSide,
}

fn anchor_of(handle: Handle, options: Options) -> Anchor {
    if options.from_center {
        return Anchor::Center;
    }
    match (handle, options.keep_ratio) {
        (Handle::N, true) => Anchor::SouthSide,
        (Handle::E, true) => Anchor::WestSide,
        (Handle::S, true) => Anchor::NorthSide,
        (Handle::W, true) => Anchor::EastSide,
        (Handle::N | Handle::W | Handle::Nw, _) => Anchor::BottomRight,
        (Handle::E | Handle::S | Handle::Se, _) => Anchor::TopLeft,
        (Handle::Ne, _) => Anchor::BottomLeft,
        (Handle::Sw, _) => Anchor::TopRight,
    }
}

/// Where the corner of a rotated element goes, so that the anchor stays in place.
fn resized_origin(
    anchor: Anchor,
    corner: Point,
    (old_w, old_h): (f64, f64),
    (new_w, new_h): (f64, f64),
    angle: f64,
) -> Point {
    let Point { x, y } = corner;
    let (sin, cos) = (angle.sin(), angle.cos());
    match anchor {
        Anchor::TopLeft => Point {
            x: x + (old_w - new_w) / 2.0
                + (new_w - old_w) / 2.0 * cos
                + (old_h - new_h) / 2.0 * sin,
            y: y + (old_h - new_h) / 2.0
                + (new_w - old_w) / 2.0 * sin
                + (new_h - old_h) / 2.0 * cos,
        },
        Anchor::TopRight => Point {
            x: x + (old_w - new_w) / 2.0 * (cos + 1.0) + (old_h - new_h) / 2.0 * sin,
            y: y + (old_h - new_h) / 2.0
                + (old_w - new_w) / 2.0 * sin
                + (new_h - old_h) / 2.0 * cos,
        },
        Anchor::BottomLeft => Point {
            x: x + (old_w - new_w) / 2.0 * (1.0 - cos) + (new_h - old_h) / 2.0 * sin,
            y: y + (old_h - new_h) / 2.0 * (cos + 1.0) + (new_w - old_w) / 2.0 * sin,
        },
        Anchor::BottomRight => Point {
            x: x + (old_w - new_w) / 2.0 * (cos + 1.0) + (new_h - old_h) / 2.0 * sin,
            y: y + (old_h - new_h) / 2.0 * (cos + 1.0) + (old_w - new_w) / 2.0 * sin,
        },
        Anchor::Center => Point {
            x: x - (new_w - old_w) / 2.0,
            y: y - (new_h - old_h) / 2.0,
        },
        Anchor::EastSide => Point {
            x: x + (old_w - new_w) / 2.0 * (cos + 1.0),
            y: y + (old_w - new_w) / 2.0 * sin + (old_h - new_h) / 2.0,
        },
        Anchor::WestSide => Point {
            x: x + (old_w - new_w) / 2.0 * (1.0 - cos),
            y: y + (new_w - old_w) / 2.0 * sin + (old_h - new_h) / 2.0,
        },
        Anchor::NorthSide => Point {
            x: x + (old_w - new_w) / 2.0 + (old_h - new_h) / 2.0 * sin,
            y: y + (new_h - old_h) / 2.0 * (cos - 1.0),
        },
        Anchor::SouthSide => Point {
            x: x + (old_w - new_w) / 2.0 + (new_h - old_h) / 2.0 * sin,
            y: y + (old_h - new_h) / 2.0 * (cos + 1.0),
        },
    }
}

/// The size that puts the dragged edge under the pointer.
fn size_at_pointer(
    latest: &Element,
    original: &Element,
    handle: Handle,
    pointer: Point,
    options: Options,
) -> (f64, f64) {
    let (original_width, original_height) = (original.width.get(), original.height.get());
    let start = resized_coords(original, (original_width, original_height));
    let center = start.top_left().center(start.bottom_right());
    let pointer = pointer.rotate(center, -original.angle.get());
    let current = resized_coords(latest, (latest.width.get(), latest.height.get()));
    let next_width = if handle.moves_west() {
        start.max_x - pointer.x
    } else if handle.moves_east() {
        pointer.x - start.min_x
    } else {
        start.width()
    };
    let next_height = if handle.moves_north() {
        start.max_y - pointer.y
    } else if handle.moves_south() {
        pointer.y - start.min_y
    } else {
        start.height()
    };
    let mut width = latest.width.get() * (next_width / current.width());
    let mut height = latest.height.get() * (next_height / current.height());
    if options.from_center {
        width = 2.0 * width - original_width;
        height = 2.0 * height - original_height;
    }
    if !options.keep_ratio {
        return (width, height);
    }
    let width_ratio = width.abs() / original_width;
    let height_ratio = height.abs() / original_height;
    if handle.is_corner() {
        let ratio = width_ratio.max(height_ratio);
        (
            original_width * ratio * sign(width),
            original_height * ratio * sign(height),
        )
    } else {
        (width * height_ratio, height * width_ratio)
    }
}

pub fn resize_one(
    scene: &mut Scene,
    latest: &Element,
    original: &Element,
    handle: Handle,
    pointer: Point,
    options: Options,
) {
    let (width, height) = size_at_pointer(latest, original, handle, pointer, options);
    let mut points = original
        .has_points()
        .then(|| rescaled_points(original, (width, height), true));
    let position = original.position();
    let corner = if original.is_linear() {
        original.bounds().top_left()
    } else {
        position
    };
    let mut origin = resized_origin(
        anchor_of(handle, options),
        corner,
        (original.width.get(), original.height.get()),
        (width, height),
        original.angle.get(),
    );
    if original.is_linear() {
        if let Some(points) = &mut points {
            // Lines keep their first point at the position.
            let first = points[0];
            origin = origin + (position - corner) + first;
            for point in points {
                *point = *point - first;
            }
        }
    }
    if width < 0.0 {
        origin.x += width;
    }
    if height < 0.0 {
        origin.y += height;
    }
    if width != 0.0 && height != 0.0 && origin.x.is_finite() && origin.y.is_finite() {
        let update = Update {
            x: Some(origin.x),
            y: Some(origin.y),
            width: Some(width.abs()),
            height: Some(height.abs()),
            points: points.map(Rc::new),
            ..Update::default()
        };
        scene.mutate(latest, update);
    }
}
