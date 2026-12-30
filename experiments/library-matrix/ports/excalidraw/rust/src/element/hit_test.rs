//! element/collision.ts and element/distance.ts: is a point on or in an element?

use super::shape::{is_loop, Shape};
use super::{Element, Kind};
use crate::geometry::{Ellipse, Point, Segment};

impl Shape {
    fn distance(&self, point: Point) -> f64 {
        let lines = self.lines.iter().map(|line| line.distance(point));
        let curves = self.curves.iter().map(|curve| curve.distance(point));
        lines.chain(curves).fold(f64::INFINITY, f64::min)
    }

    fn intersections(&self, segment: &Segment) -> Vec<Point> {
        let bounds = segment.bounds();
        let lines = self
            .lines
            .iter()
            .filter_map(|line| line.intersection(segment));
        let curves = self
            .curves
            .iter()
            // The bounds are the cheap check.
            .filter(|curve| curve.bounds().intersects(bounds))
            .filter_map(|curve| curve.intersection(segment));
        lines.chain(curves).collect()
    }
}

impl Element {
    fn as_ellipse(&self) -> Ellipse {
        Ellipse {
            center: self.bounds().center(),
            half_width: self.width.get() / 2.0,
            half_height: self.height.get() / 2.0,
        }
    }

    /// From the point to the outline. A box stays unrotated and the point turns the other way.
    fn distance(&self, point: Point) -> f64 {
        if self.has_points() {
            return self.shape().distance(point);
        }
        let point = point.rotate(self.bounds().center(), -self.angle.get());
        match self.kind {
            Kind::Ellipse => self.as_ellipse().distance(point),
            _ => self.shape().distance(point),
        }
    }

    fn intersections(&self, segment: &Segment) -> Vec<Point> {
        if !segment.bounds().intersects(self.bounds()) {
            return Vec::new();
        }
        if self.has_points() {
            return self.shape().intersections(segment);
        }
        let center = self.bounds().center();
        let angle = self.angle.get();
        let segment = Segment::new(
            segment.start.rotate(center, -angle),
            segment.end.rotate(center, -angle),
        );
        let hits = match self.kind {
            Kind::Ellipse => self.as_ellipse().intersections(&segment),
            _ => self.shape().intersections(&segment),
        };
        hits.into_iter()
            .map(|hit| hit.rotate(center, angle))
            .collect()
    }

    /// Counts how often a ray from the point crosses the outline: an odd number means inside.
    fn is_inside(&self, point: Point) -> bool {
        if self.has_points() && !is_loop(&self.points()) {
            return false;
        }
        let bounds = self.bounds();
        if !bounds.contains(point) {
            return false;
        }
        let center = bounds.top_left().center(bounds.bottom_right());
        let from_center = point - center;
        let direction = if from_center.magnitude_squared() < 0.1 * 0.1 {
            Point::new(0.0, 1.0)
        } else {
            from_center
        };
        let reach = self.width.get().max(self.height.get()) * 2.0;
        let away = direction.normalize() * reach + center;
        let hits = self.intersections(&Segment::new(point, away));
        let distinct = hits
            .iter()
            .enumerate()
            .filter(|&(i, &hit)| hits.iter().position(|other| other.is_near(hit)) == Some(i))
            .count();
        distinct % 2 == 1
    }

    /// Is the element filled, so that a hit inside counts?
    fn tests_inside(&self) -> bool {
        self.kind != Kind::Arrow
            && !self.is_transparent()
            && (!self.has_points() || is_loop(&self.points()))
    }

    pub fn is_hit(&self, point: Point, threshold: f64) -> bool {
        // The box rules out almost every element before the exact test.
        let bounds = self.unrotated_bounds();
        let unrotated = point.rotate(bounds.center(), -self.angle.get());
        let is_near = unrotated.x >= bounds.min_x - threshold
            && unrotated.x <= bounds.max_x + threshold
            && unrotated.y >= bounds.min_y - threshold
            && unrotated.y <= bounds.max_y + threshold;
        is_near
            && ((self.tests_inside() && self.is_inside(point)) || self.distance(point) <= threshold)
    }
}
