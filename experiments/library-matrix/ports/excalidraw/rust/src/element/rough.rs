//! The parts of roughjs 4.6 that the package gets curve geometry from: the paths of lines, polygons
//! and curves with their solid fill.

use super::random::Random;
use crate::geometry::Point;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Move(Point),
    LineTo(Point),
    CurveTo(Point, Point, Point),
}

pub enum OpSet {
    Path(Vec<Op>),
    #[expect(dead_code, reason = "drawn by the renderer, which is not ported")]
    FillPath(Vec<Op>),
}

pub struct Options {
    pub seed: i32,
    pub random: Random,
    pub roughness: f64,
    pub multi_stroke: bool,
    pub preserve_vertices: bool,
    pub fill: bool,
}

const MAX_RANDOMNESS_OFFSET: f64 = 2.0;
const BOWING: f64 = 1.0;
const CURVE_TIGHTNESS: f64 = 0.0;
const FILL_SHAPE_ROUGHNESS_GAIN: f64 = 0.8;

impl Options {
    fn offset_with_gain(&self, x: f64, gain: f64) -> f64 {
        self.roughness * gain * (self.random.next() * (x - -x) + -x)
    }

    fn offset(&self, x: f64) -> f64 {
        self.offset_with_gain(x, 1.0)
    }
}

fn line(a: Point, b: Point, o: &Options, overlay: bool) -> [Op; 2] {
    let length_squared = (a.x - b.x).powf(2.0) + (a.y - b.y).powf(2.0);
    let length = length_squared.sqrt();
    let gain = if length < 200.0 {
        1.0
    } else if length > 500.0 {
        0.4
    } else {
        -0.0016668 * length + 1.233334
    };
    let full = if MAX_RANDOMNESS_OFFSET * MAX_RANDOMNESS_OFFSET * 100.0 > length_squared {
        length / 10.0
    } else {
        MAX_RANDOMNESS_OFFSET
    };
    let reach = if overlay { full / 2.0 } else { full };
    let jitter = || o.offset_with_gain(reach, gain);
    let vertex_jitter = || if o.preserve_vertices { 0.0 } else { jitter() };
    let diverge = 0.2 + o.random.next() * 0.2;
    let bend_x = o.offset_with_gain(BOWING * MAX_RANDOMNESS_OFFSET * (b.y - a.y) / 200.0, gain);
    let bend_y = o.offset_with_gain(BOWING * MAX_RANDOMNESS_OFFSET * (a.x - b.x) / 200.0, gain);
    // Fields are evaluated in order, so the generator is read as in roughjs.
    let start = Point {
        x: a.x + vertex_jitter(),
        y: a.y + vertex_jitter(),
    };
    let control1 = Point {
        x: bend_x + a.x + (b.x - a.x) * diverge + jitter(),
        y: bend_y + a.y + (b.y - a.y) * diverge + jitter(),
    };
    let control2 = Point {
        x: bend_x + a.x + 2.0 * (b.x - a.x) * diverge + jitter(),
        y: bend_y + a.y + 2.0 * (b.y - a.y) * diverge + jitter(),
    };
    let end = Point {
        x: b.x + vertex_jitter(),
        y: b.y + vertex_jitter(),
    };
    [Op::Move(start), Op::CurveTo(control1, control2, end)]
}

fn double_line(ops: &mut Vec<Op>, a: Point, b: Point, o: &Options) {
    ops.extend(line(a, b, o, false));
    if o.multi_stroke {
        ops.extend(line(a, b, o, true));
    }
}

fn linear_ops(points: &[Point], close: bool, o: &Options) -> Vec<Op> {
    let mut ops = Vec::new();
    for pair in points.windows(2) {
        double_line(&mut ops, pair[0], pair[1], o);
    }
    if let (true, [first, _, .., last]) = (close && points.len() > 2, points) {
        double_line(&mut ops, *last, *first, o);
    }
    ops
}

/// A curve through all but the first and the last point.
fn spline_ops(points: &[Point]) -> Vec<Op> {
    let s = 1.0 - CURVE_TIGHTNESS;
    let mut ops = vec![Op::Move(points[1])];
    for window in points.windows(4) {
        let &[previous, point, next, after_next] = window else {
            unreachable!("windows of four")
        };
        ops.push(Op::CurveTo(
            Point {
                x: point.x + (s * next.x - s * previous.x) / 6.0,
                y: point.y + (s * next.y - s * previous.y) / 6.0,
            },
            Point {
                x: next.x + (s * point.x - s * after_next.x) / 6.0,
                y: next.y + (s * point.y - s * after_next.y) / 6.0,
            },
            next,
        ));
    }
    ops
}

fn curve_with_offset(points: &[Point], reach: f64, o: &Options) -> Vec<Op> {
    let jittered = |point: Point| Point {
        x: point.x + o.offset(reach),
        y: point.y + o.offset(reach),
    };
    let last = points.len() - 1;
    let mut spline = vec![jittered(points[0]), jittered(points[0])];
    for (i, &point) in points.iter().enumerate().skip(1) {
        spline.push(jittered(point));
        if i == last {
            spline.push(jittered(point));
        }
    }
    spline_ops(&spline)
}

fn curve_ops(points: &[Point], o: &Options) -> Vec<Op> {
    let mut ops = curve_with_offset(points, 1.0 * (1.0 + o.roughness * 0.2), o);
    if o.multi_stroke {
        let seed = o.seed + 1;
        let second = Options {
            seed,
            random: Random::new(seed),
            ..*o
        };
        ops.extend(curve_with_offset(
            points,
            1.5 * (1.0 + o.roughness * 0.22),
            &second,
        ));
    }
    ops
}

fn solid_fill(points: &[Point], o: &Options) -> Vec<Op> {
    let corner = |point: Point| Point {
        x: point.x + o.offset(MAX_RANDOMNESS_OFFSET),
        y: point.y + o.offset(MAX_RANDOMNESS_OFFSET),
    };
    points
        .iter()
        .enumerate()
        .map(|(i, &point)| match i {
            0 => Op::Move(corner(point)),
            _ => Op::LineTo(corner(point)),
        })
        .collect()
}

fn merge_shape(ops: Vec<Op>) -> Vec<Op> {
    ops.into_iter()
        .enumerate()
        .filter(|(i, op)| *i == 0 || !matches!(op, Op::Move(_)))
        .map(|(_, op)| op)
        .collect()
}

pub fn linear_path(points: &[Point], o: &Options) -> Vec<OpSet> {
    vec![OpSet::Path(linear_ops(points, false, o))]
}

pub fn polygon(points: &[Point], o: &Options) -> Vec<OpSet> {
    let outline = linear_ops(points, true, o);
    if o.fill {
        vec![OpSet::FillPath(solid_fill(points, o)), OpSet::Path(outline)]
    } else {
        vec![OpSet::Path(outline)]
    }
}

pub fn curve(points: &[Point], o: &Options) -> Vec<OpSet> {
    let outline = curve_ops(points, o);
    if !o.fill || points.len() < 3 {
        return vec![OpSet::Path(outline)];
    }
    let smooth = Options {
        random: o.random.clone(),
        multi_stroke: false,
        roughness: if o.roughness == 0.0 {
            0.0
        } else {
            o.roughness + FILL_SHAPE_ROUGHNESS_GAIN
        },
        ..*o
    };
    let fill = merge_shape(curve_ops(points, &smooth));
    vec![OpSet::FillPath(fill), OpSet::Path(outline)]
}

/// The outline of a drawing.
pub fn path_ops(sets: Vec<OpSet>) -> Vec<Op> {
    sets.into_iter()
        .find_map(|set| match set {
            OpSet::Path(ops) => Some(ops),
            OpSet::FillPath(_) => None,
        })
        .unwrap_or_default()
}
