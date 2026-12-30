use super::point::PRECISION;
use super::{Bounds, Point};

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub start: Point,
    pub end: Point,
}

impl Segment {
    pub fn new(start: Point, end: Point) -> Segment {
        Segment { start, end }
    }

    pub fn bounds(&self) -> Bounds {
        Bounds {
            min_x: self.start.x.min(self.end.x),
            min_y: self.start.y.min(self.end.y),
            max_x: self.start.x.max(self.end.x),
            max_y: self.start.y.max(self.end.y),
        }
    }

    pub fn distance(&self, point: Point) -> f64 {
        let direction = self.end - self.start;
        let length_squared = direction.magnitude_squared();
        let along = if length_squared == 0.0 {
            -1.0
        } else {
            (point - self.start).dot(direction) / length_squared
        };
        let nearest = if along < 0.0 {
            self.start
        } else if along > 1.0 {
            self.end
        } else {
            self.start + direction * along
        };
        (point - nearest).magnitude_squared().sqrt()
    }

    /// Where the infinite lines through two segments meet.
    fn line_intersection(&self, other: &Segment) -> Option<Point> {
        let a1 = self.end.y - self.start.y;
        let b1 = self.start.x - self.end.x;
        let a2 = other.end.y - other.start.y;
        let b2 = other.start.x - other.end.x;
        let d = a1 * b2 - a2 * b1;
        if d == 0.0 {
            return None;
        }
        let c1 = a1 * self.start.x + b1 * self.start.y;
        let c2 = a2 * other.start.x + b2 * other.start.y;
        Some(Point {
            x: (c1 * b2 - c2 * b1) / d,
            y: (a1 * c2 - a2 * c1) / d,
        })
    }

    fn passes(&self, point: Point) -> bool {
        self.distance(point) < PRECISION
    }

    pub fn intersection(&self, other: &Segment) -> Option<Point> {
        self.line_intersection(other)
            .filter(|&point| other.passes(point) && self.passes(point))
    }
}
