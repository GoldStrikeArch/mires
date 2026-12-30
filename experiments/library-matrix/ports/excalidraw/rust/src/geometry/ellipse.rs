use super::{sign, Point, Segment};

/// An ellipse whose axes are horizontal and vertical.
#[derive(Clone, Copy, Debug)]
pub struct Ellipse {
    pub center: Point,
    pub half_width: f64,
    pub half_height: f64,
}

impl Ellipse {
    pub fn distance(&self, point: Point) -> f64 {
        let (a, b) = (self.half_width, self.half_height);
        let translated = point + self.center * -1.0;
        let (px, py) = (translated.x.abs(), translated.y.abs());
        let (mut tx, mut ty) = (0.707_f64, 0.707_f64);
        for _ in 0..3 {
            let ex = (a * a - b * b) * tx.powf(3.0) / a;
            let ey = (b * b - a * a) * ty.powf(3.0) / b;
            let rx = a * tx - ex;
            let ry = b * ty - ey;
            let qx = px - ex;
            let qy = py - ey;
            let r = ry.hypot(rx);
            let q = qy.hypot(qx);
            let x = ((qx * r / q + ex) / a).max(0.0).min(1.0);
            let y = ((qy * r / q + ey) / b).max(0.0).min(1.0);
            let t = y.hypot(x);
            tx = x / t;
            ty = y / t;
        }
        translated.distance(Point {
            x: a * tx * sign(translated.x),
            y: b * ty * sign(translated.y),
        })
    }

    pub fn intersections(&self, segment: &Segment) -> Vec<Point> {
        let (rx, ry) = (self.half_width, self.half_height);
        let direction = segment.end - segment.start;
        let offset = segment.start - self.center;
        let scaled = |v: Point| Point::new(v.x / (rx * rx), v.y / (ry * ry));
        let a = direction.dot(scaled(direction));
        let b = direction.dot(scaled(offset));
        let c = offset.dot(scaled(offset)) - 1.0;
        let d = b * b - a * c;
        let hit_at = |t: f64| {
            (0.0..=1.0)
                .contains(&t)
                .then(|| segment.start + direction * t)
        };
        if d > 0.0 {
            [hit_at((-b - d.sqrt()) / a), hit_at((-b + d.sqrt()) / a)]
                .into_iter()
                .flatten()
                .collect()
        } else if d == 0.0 {
            hit_at(-b / a).into_iter().collect()
        } else {
            Vec::new()
        }
    }
}
