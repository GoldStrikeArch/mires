//! element/bounds.ts: where an element is, with and without its rotation.

use std::cell::Cell;
use std::rc::Rc;

use super::random::Random;
use super::rough::{self, Op};
use super::shape::is_loop;
use super::{Element, Kind, StrokeStyle};
use crate::geometry::{Bounds, Curve, Point};

pub fn rough_options(element: &Element) -> rough::Options {
    let (width, height) = (element.width.get(), element.height.get());
    let max_size = width.max(height);
    let min_size = width.min(height);
    let roughness = f64::from(element.roughness);
    // Small elements get less roughness.
    let keeps = (min_size >= 20.0 && max_size >= 50.0)
        || (min_size >= 15.0 && element.roundness.is_some() && element.kind == Kind::Line)
        || max_size >= 50.0;
    rough::Options {
        seed: element.seed,
        random: Random::new(element.seed),
        roughness: if keeps {
            roughness
        } else {
            (roughness / if max_size < 10.0 { 3.0 } else { 2.0 }).min(2.5)
        },
        multi_stroke: element.stroke_style == StrokeStyle::Solid,
        preserve_vertices: element.roughness < 2,
        fill: element.kind == Kind::Line
            && is_loop(&element.points())
            && element.background_color != "transparent",
    }
}

/// The bounds of the curves in a path.
pub fn curve_bounds(ops: &[Op], transform: impl Fn(Point) -> Point) -> Bounds {
    let mut current = Point::ORIGIN;
    let mut bounds = Bounds::EMPTY;
    for op in ops {
        match *op {
            Op::Move(point) => current = point,
            Op::CurveTo(control1, control2, end) => {
                let curve = Curve::new(
                    transform(current),
                    transform(control1),
                    transform(control2),
                    transform(end),
                );
                current = end;
                bounds = bounds.union(curve.bounds());
            }
            Op::LineTo(_) => {}
        }
    }
    bounds
}

/// The bounds are kept for each version of an element.
fn cached(
    cache: &Cell<Option<(u32, Bounds)>>,
    element: &Element,
    compute: impl FnOnce() -> Bounds,
) -> Bounds {
    let version = element.version.get();
    match cache.get() {
        Some((cached, bounds)) if cached == version => bounds,
        _ => {
            let bounds = compute();
            cache.set(Some((version, bounds)));
            bounds
        }
    }
}

impl Element {
    /// `getElementAbsoluteCoords`: the box before rotation.
    pub fn coords(&self) -> Bounds {
        let Point { x, y } = self.position();
        if self.has_points() {
            Bounds::of_points(self.points().iter().copied()).translate(x, y)
        } else {
            Bounds {
                min_x: x,
                min_y: y,
                max_x: x + self.width.get(),
                max_y: y + self.height.get(),
            }
        }
    }

    /// The point that the element rotates around.
    fn pivot(&self, coords: Bounds) -> Point {
        if self.has_points() {
            coords.top_left().center(coords.bottom_right())
        } else {
            Point {
                x: self.x.get() + self.width.get() / 2.0,
                y: self.y.get() + self.height.get() / 2.0,
            }
        }
    }

    fn linear_bounds(&self, pivot: Point, angle: f64) -> Bounds {
        let position = self.position();
        let points = self.points();
        let options = rough_options(self);
        let drawing = if self.roundness.is_some() {
            rough::curve(&points, &options)
        } else if options.fill {
            rough::polygon(&points, &options)
        } else {
            rough::linear_path(&points, &options)
        };
        curve_bounds(&rough::path_ops(drawing), |point| {
            (position + point).rotate(pivot, angle)
        })
    }

    fn compute_bounds(&self, angle: f64) -> Bounds {
        let coords = self.coords();
        let Bounds {
            min_x,
            min_y,
            max_x,
            max_y,
        } = coords;
        let pivot = self.pivot(coords);
        let rotated = |x, y| Point::new(x, y).rotate(pivot, angle);
        match self.kind {
            Kind::Freedraw => {
                let position = self.position();
                let pivot = pivot - position;
                let points = self.points();
                Bounds::of_points(points.iter().map(|point| point.rotate(pivot, angle)))
                    .translate(position.x, position.y)
            }
            Kind::Line | Kind::Arrow => self.linear_bounds(pivot, angle),
            Kind::Diamond => Bounds::of_points([
                rotated(pivot.x, min_y),
                rotated(pivot.x, max_y),
                rotated(min_x, pivot.y),
                rotated(max_x, pivot.y),
            ]),
            Kind::Ellipse => {
                let w = (max_x - min_x) / 2.0;
                let h = (max_y - min_y) / 2.0;
                let (sin, cos) = (angle.sin(), angle.cos());
                let half_width = (w * cos).hypot(h * sin);
                let half_height = (h * cos).hypot(w * sin);
                Bounds {
                    min_x: pivot.x - half_width,
                    min_y: pivot.y - half_height,
                    max_x: pivot.x + half_width,
                    max_y: pivot.y + half_height,
                }
            }
            Kind::Rectangle | Kind::Selection => Bounds::of_points([
                rotated(min_x, min_y),
                rotated(min_x, max_y),
                rotated(max_x, max_y),
                rotated(max_x, min_y),
            ]),
        }
    }

    pub fn bounds(&self) -> Bounds {
        cached(&self.cache.bounds, self, || {
            self.compute_bounds(self.angle.get())
        })
    }

    pub fn unrotated_bounds(&self) -> Bounds {
        if self.angle.get() == 0.0 {
            return self.bounds();
        }
        cached(&self.cache.unrotated_bounds, self, || {
            self.compute_bounds(0.0)
        })
    }
}

pub fn common_bounds<'a>(elements: impl IntoIterator<Item = &'a Rc<Element>>) -> Bounds {
    let mut elements = elements.into_iter().peekable();
    if elements.peek().is_none() {
        return Bounds {
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
        };
    }
    elements.fold(Bounds::EMPTY, |bounds, element| {
        bounds.union(element.bounds())
    })
}
