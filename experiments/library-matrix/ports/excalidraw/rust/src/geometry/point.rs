use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

pub const PRECISION: f64 = 10e-5;

/// A point, or a vector between two points.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Add for Point {
    type Output = Point;

    fn add(self, other: Point) -> Point {
        Point::new(self.x + other.x, self.y + other.y)
    }
}

impl Sub for Point {
    type Output = Point;

    fn sub(self, other: Point) -> Point {
        Point::new(self.x - other.x, self.y - other.y)
    }
}

impl Mul<f64> for Point {
    type Output = Point;

    fn mul(self, factor: f64) -> Point {
        Point::new(self.x * factor, self.y * factor)
    }
}

impl Point {
    pub const ORIGIN: Point = Point::new(0.0, 0.0);

    pub const fn new(x: f64, y: f64) -> Point {
        Point { x, y }
    }

    pub fn dot(self, other: Point) -> f64 {
        self.x * other.x + self.y * other.y
    }

    pub fn magnitude_squared(self) -> f64 {
        self.dot(self)
    }

    pub fn normalize(self) -> Point {
        let magnitude = self.magnitude_squared().sqrt();
        if magnitude == 0.0 {
            Point::ORIGIN
        } else {
            Point::new(self.x / magnitude, self.y / magnitude)
        }
    }

    pub fn center(self, other: Point) -> Point {
        Point::new((self.x + other.x) / 2.0, (self.y + other.y) / 2.0)
    }

    pub fn rotate(self, center: Point, angle: f64) -> Point {
        let (dx, dy) = (self.x - center.x, self.y - center.y);
        Point {
            x: dx * angle.cos() - dy * angle.sin() + center.x,
            y: dx * angle.sin() + dy * angle.cos() + center.y,
        }
    }

    pub fn distance(self, other: Point) -> f64 {
        (other.x - self.x).hypot(other.y - self.y)
    }

    pub fn is_near(self, other: Point) -> bool {
        (self.x - other.x).abs() < PRECISION && (self.y - other.y).abs() < PRECISION
    }
}

pub fn normalize_angle(angle: f64) -> f64 {
    const FULL_TURN: f64 = 2.0 * PI;
    if angle < 0.0 {
        angle % FULL_TURN + FULL_TURN
    } else {
        angle % FULL_TURN
    }
}
