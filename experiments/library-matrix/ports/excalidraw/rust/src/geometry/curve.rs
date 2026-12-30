use super::{Bounds, Point, Segment};

/// A cubic Bézier curve.
#[derive(Clone, Copy, Debug)]
pub struct Curve {
    pub start: Point,
    pub control1: Point,
    pub control2: Point,
    pub end: Point,
}

fn blend(t: f64, a: f64, b: f64, c: f64, d: f64) -> f64 {
    (1.0 - t).powf(3.0) * a
        + 3.0 * (1.0 - t).powf(2.0) * t * b
        + 3.0 * (1.0 - t) * t.powf(2.0) * c
        + t.powf(3.0) * d
}

/// The partial derivatives of `f`, by central differences.
fn gradient(f: impl Fn(f64, f64) -> f64, t: f64, s: f64) -> (f64, f64) {
    const DELTA: f64 = 1e-6;
    (
        (f(t + DELTA, s) - f(t - DELTA, s)) / (2.0 * DELTA),
        (f(t, s + DELTA) - f(t, s - DELTA)) / (2.0 * DELTA),
    )
}

/// Newton's method for a zero of `f` near `(t, s)`.
fn solve(f: impl Fn(f64, f64) -> Point, mut t: f64, mut s: f64) -> Option<(f64, f64)> {
    const TOLERANCE: f64 = 1e-3;
    const MAX_ITERATIONS: usize = 10;
    for _ in 0..MAX_ITERATIONS {
        let value = f(t, s);
        let (xt, xs) = gradient(|t, s| f(t, s).x, t, s);
        let (yt, ys) = gradient(|t, s| f(t, s).y, t, s);
        let determinant = xt * ys - xs * yt;
        if determinant == 0.0 {
            return None;
        }
        t += ys / determinant * -value.x + -xs / determinant * -value.y;
        s += -yt / determinant * -value.x + xt / determinant * -value.y;
        let value = f(t, s);
        if value.x.abs().max(value.y.abs()) < TOLERANCE {
            return Some((t, s));
        }
    }
    None
}

/// The values of one coordinate at its turning points.
fn extremes(p0: f64, p1: f64, p2: f64, p3: f64) -> [Option<f64>; 2] {
    let i = p1 - p0;
    let j = p2 - p1;
    let k = p3 - p2;
    let a = 3.0 * i - 6.0 * j + 3.0 * k;
    let b = 6.0 * j - 6.0 * i;
    let c = 3.0 * i;
    let discriminant = b * b - 4.0 * a * c;
    let value_at = |t: f64| (0.0..=1.0).contains(&t).then(|| blend(t, p0, p1, p2, p3));
    if discriminant < 0.0 {
        [None, None]
    } else if a == 0.0 {
        [value_at(-c / b); 2]
    } else {
        [
            value_at((-b + discriminant.sqrt()) / (2.0 * a)),
            value_at((-b - discriminant.sqrt()) / (2.0 * a)),
        ]
    }
}

fn range(p0: f64, p1: f64, p2: f64, p3: f64) -> (f64, f64) {
    extremes(p0, p1, p2, p3)
        .into_iter()
        .flatten()
        .fold((p0.min(p3), p0.max(p3)), |(low, high), value| {
            (low.min(value), high.max(value))
        })
}

impl Curve {
    pub fn new(start: Point, control1: Point, control2: Point, end: Point) -> Curve {
        Curve {
            start,
            control1,
            control2,
            end,
        }
    }

    fn at(&self, t: f64) -> Point {
        let Curve {
            start,
            control1,
            control2,
            end,
        } = self;
        Point {
            x: blend(t, start.x, control1.x, control2.x, end.x),
            y: blend(t, start.y, control1.y, control2.y, end.y),
        }
    }

    pub fn bounds(&self) -> Bounds {
        let Curve {
            start,
            control1,
            control2,
            end,
        } = self;
        let (min_x, max_x) = range(start.x, control1.x, control2.x, end.x);
        let (min_y, max_y) = range(start.y, control1.y, control2.y, end.y);
        Bounds {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// The first point that the search finds, if any.
    pub fn intersection(&self, segment: &Segment) -> Option<Point> {
        let difference = |t, s| self.at(t) - (segment.start + (segment.end - segment.start) * s);
        [0.5, 0.2, 0.8].into_iter().find_map(|guess| {
            let (t, s) = solve(difference, guess, 0.0)?;
            let is_on_both = (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&s);
            is_on_both.then(|| self.at(t))
        })
    }

    fn closest_point(&self, point: Point) -> Point {
        const TOLERANCE: f64 = 1e-3;
        const MAX_STEPS: u32 = 30;
        let distance_at = |t: f64| point.distance(self.at(t));
        let mut closest = 0;
        let mut least = f64::INFINITY;
        for step in 0..MAX_STEPS {
            let distance = distance_at(f64::from(step) / f64::from(MAX_STEPS));
            if distance < least {
                least = distance;
                closest = step;
            }
        }
        // A binary search for the minimum between the neighbors of the closest step.
        let mut low = ((f64::from(closest) - 1.0) / f64::from(MAX_STEPS)).max(0.0);
        let mut high = (f64::from(closest + 1) / f64::from(MAX_STEPS)).min(1.0);
        let mut middle = low;
        while high - low > TOLERANCE {
            middle = (high + low) / 2.0;
            if distance_at(middle - TOLERANCE) < distance_at(middle + TOLERANCE) {
                high = middle;
            } else {
                low = middle;
            }
        }
        self.at(middle)
    }

    pub fn distance(&self, point: Point) -> f64 {
        point.distance(self.closest_point(point))
    }
}
