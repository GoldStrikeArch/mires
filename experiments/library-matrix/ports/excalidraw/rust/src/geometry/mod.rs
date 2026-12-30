//! The parts of `@excalidraw/math` that elements need.

mod bounds;
mod curve;
mod ellipse;
mod point;
mod segment;

pub use bounds::Bounds;
pub use curve::Curve;
pub use ellipse::Ellipse;
pub use point::{normalize_angle, Point};
pub use segment::Segment;

/// `Math.sign`, which is 0 for 0 where `f64::signum` is 1.
pub fn sign(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value.signum()
    }
}
