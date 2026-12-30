//! An element as line segments and curves, for hit tests: element/utils.ts and the collision part of
//! element/shape.ts.

use std::rc::Rc;

use super::random::Random;
use super::rough::{self, Op};
use super::{Element, Kind, Roundness};
use crate::geometry::{Bounds, Curve, Point, Segment};

/// Boxes are in their unrotated position, and elements with points in their rotated one.
#[derive(Default)]
pub struct Shape {
    pub lines: Vec<Segment>,
    pub curves: Vec<Curve>,
}

/// Are the first and the last point close enough to close the path?
pub fn is_loop(points: &[Point]) -> bool {
    match points {
        [first, _, .., last] if points.len() >= 3 => first.distance(*last) <= 8.0,
        _ => false,
    }
}

fn distance_squared(a: Point, b: Point) -> f64 {
    (a.x - b.x).powf(2.0) + (a.y - b.y).powf(2.0)
}

fn distance_to_segment_squared(p: Point, v: Point, w: Point) -> f64 {
    let length = distance_squared(v, w);
    if length == 0.0 {
        return distance_squared(p, v);
    }
    let t = (((p.x - v.x) * (w.x - v.x) + (p.y - v.y) * (w.y - v.y)) / length)
        .min(1.0)
        .max(0.0);
    distance_squared(p, v + (w - v) * t)
}

/// Ramer–Douglas–Peucker, from points-on-curve.
fn simplify_into(kept: &mut Vec<Point>, points: &[Point], epsilon: f64) {
    let (first, last) = (points[0], points[points.len() - 1]);
    let mut most = 0.0;
    let mut farthest = 1;
    for (i, &point) in points.iter().enumerate().take(points.len() - 1).skip(1) {
        let distance = distance_to_segment_squared(point, first, last);
        if distance > most {
            most = distance;
            farthest = i;
        }
    }
    if most.sqrt() > epsilon {
        simplify_into(kept, &points[..=farthest], epsilon);
        simplify_into(kept, &points[farthest..], epsilon);
    } else {
        kept.push(last);
    }
}

fn simplify(points: &[Point], epsilon: f64) -> Vec<Point> {
    let mut kept = vec![points[0]];
    simplify_into(&mut kept, points, epsilon);
    kept
}

impl Op {
    fn map(self, f: impl Fn(Point) -> Point) -> Op {
        match self {
            Op::Move(p) => Op::Move(f(p)),
            Op::LineTo(p) => Op::LineTo(f(p)),
            Op::CurveTo(a, b, p) => Op::CurveTo(f(a), f(b), f(p)),
        }
    }
}

/// The sides that join four corner curves, which are in order around the shape.
fn with_sides(corners: [Curve; 4]) -> Shape {
    let [a, b, c, d] = corners;
    Shape {
        lines: vec![
            Segment::new(a.end, b.start),
            Segment::new(b.end, c.start),
            Segment::new(c.end, d.start),
            Segment::new(d.end, a.start),
        ],
        curves: corners.to_vec(),
    }
}

impl Element {
    fn corner_radius(&self, size: f64) -> f64 {
        const PROPORTIONAL: f64 = 0.25;
        const ADAPTIVE: f64 = 32.0;
        match self.roundness {
            None => 0.0,
            Some(Roundness::Adaptive) if size > ADAPTIVE / PROPORTIONAL => ADAPTIVE,
            Some(_) => size * PROPORTIONAL,
        }
    }

    /// The path of an element with points, rotated but still relative to its position.
    fn collision_ops(&self) -> Vec<Op> {
        let position = self.position();
        let angle = self.angle.get();
        let points = self.points();
        let center = Bounds::of_points(points.iter().map(|&point| position + point)).center();
        let rotated = |point: Point| (position + point).rotate(center, angle) - position;
        let curve = |through: &[Point]| {
            let options = rough::Options {
                seed: self.seed,
                random: Random::new(self.seed),
                roughness: 0.0,
                multi_stroke: false,
                preserve_vertices: true,
                fill: false,
            };
            rough::path_ops(rough::curve(through, &options))
                .into_iter()
                .take(points.len())
                .map(|op| op.map(rotated))
                .collect()
        };
        if self.kind == Kind::Freedraw {
            curve(&simplify(&points, 0.75))
        } else if self.roundness.is_none() {
            points
                .iter()
                .enumerate()
                .map(|(i, &point)| match i {
                    0 => Op::Move(rotated(point)),
                    _ => Op::LineTo(rotated(point)),
                })
                .collect()
        } else {
            curve(&points)
        }
    }

    fn path_shape(&self) -> Shape {
        let position = self.position();
        let mut shape = Shape::default();
        let mut previous = Point::ORIGIN;
        for op in self.collision_ops() {
            previous = match op {
                Op::Move(p) => p,
                Op::LineTo(p) => {
                    shape
                        .lines
                        .push(Segment::new(position + previous, position + p));
                    p
                }
                Op::CurveTo(a, b, p) => {
                    shape.curves.push(Curve::new(
                        position + previous,
                        position + a,
                        position + b,
                        position + p,
                    ));
                    p
                }
            };
        }
        shape
    }

    fn rectangle_shape(&self) -> Shape {
        let (width, height) = (self.width.get(), self.height.get());
        let radius = match self.corner_radius(width.min(height)) {
            0.0 => 0.01,
            radius => radius,
        };
        let Point { x: left, y: top } = self.position();
        let (right, bottom) = (left + width, top + height);
        // From one end of a corner two thirds of the way to its vertex.
        let corner = |start: (f64, f64), vertex: (f64, f64), end: (f64, f64)| {
            let towards = |(x, y): (f64, f64)| Point {
                x: x + 2.0 / 3.0 * (vertex.0 - x),
                y: y + 2.0 / 3.0 * (vertex.1 - y),
            };
            Curve::new(
                Point::new(start.0, start.1),
                towards(start),
                towards(end),
                Point::new(end.0, end.1),
            )
        };
        with_sides([
            corner((left, top + radius), (left, top), (left + radius, top)),
            corner((right - radius, top), (right, top), (right, top + radius)),
            corner(
                (right, bottom - radius),
                (right, bottom),
                (right - radius, bottom),
            ),
            corner(
                (left + radius, bottom),
                (left, bottom),
                (left, bottom - radius),
            ),
        ])
    }

    fn diamond_shape(&self) -> Shape {
        let (width, height) = (self.width.get(), self.height.get());
        let Point { x, y } = self.position();
        // One more, because roughjs could not draw a 0.
        let top_x = (width / 2.0).floor() + 1.0;
        let right_y = (height / 2.0).floor() + 1.0;
        let radius = |side: f64| match self.roundness {
            None => side * 0.01,
            Some(_) => self.corner_radius(side.abs()),
        };
        let (vertical, horizontal) = (radius(top_x), radius(right_y));
        let corner = |vertex: Point, from: (f64, f64), to: (f64, f64)| {
            Curve::new(
                Point::new(vertex.x + from.0, vertex.y + from.1),
                vertex,
                vertex,
                Point::new(vertex.x + to.0, vertex.y + to.1),
            )
        };
        with_sides([
            corner(
                Point::new(x + width, y + right_y),
                (-vertical, -horizontal),
                (-vertical, horizontal),
            ),
            corner(
                Point::new(x + top_x, y + height),
                (vertical, -horizontal),
                (-vertical, -horizontal),
            ),
            corner(
                Point::new(x + 0.0, y + right_y),
                (vertical, horizontal),
                (vertical, -horizontal),
            ),
            corner(
                Point::new(x + top_x, y + 0.0),
                (-vertical, horizontal),
                (vertical, horizontal),
            ),
        ])
    }

    /// The outline, computed once for each version of the element. An ellipse has none: it is
    /// tested as a whole.
    pub fn shape(&self) -> Rc<Shape> {
        let version = self.version.get();
        if let Some((cached, shape)) = &*self.cache.shape.borrow() {
            if *cached == version {
                return Rc::clone(shape);
            }
        }
        let shape = Rc::new(match self.kind {
            Kind::Line | Kind::Arrow | Kind::Freedraw => self.path_shape(),
            Kind::Diamond => self.diamond_shape(),
            Kind::Rectangle | Kind::Selection => self.rectangle_shape(),
            Kind::Ellipse => Shape::default(),
        });
        self.cache.shape.replace(Some((version, Rc::clone(&shape))));
        shape
    }
}
