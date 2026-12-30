//! Makes the elements a person draws: boxes, closed and open lines, arrows and pencil strokes.

use std::f64::consts::PI;
use std::rc::Rc;

use super::random::Mulberry32;
use crate::element::{size_of_points, Element, Kind, Options, Roundness, StrokeStyle};
use crate::geometry::Point;

pub const COLORS: [&str; 5] = [
    "transparent",
    "#a5d8ff",
    "#ffec99",
    "#b2f2bb80",
    "#ffffff00",
];

const KINDS: [Kind; 8] = [
    Kind::Rectangle,
    Kind::Rectangle,
    Kind::Diamond,
    Kind::Ellipse,
    Kind::Line,
    Kind::Line,
    Kind::Arrow,
    Kind::Freedraw,
];

const STROKE_STYLES: [StrokeStyle; 3] =
    [StrokeStyle::Solid, StrokeStyle::Dashed, StrokeStyle::Dotted];

pub fn roundness_of(kind: Kind) -> Roundness {
    match kind {
        Kind::Rectangle => Roundness::Adaptive,
        _ => Roundness::Proportional,
    }
}

pub struct Generator {
    random: Rc<Mulberry32>,
    prefix: String,
    pub spread: f64,
    created: u32,
}

fn path(random: &Mulberry32, count: u32, reach: f64, closed: bool) -> Vec<Point> {
    let mut point = Point::ORIGIN;
    let mut points = vec![point];
    for _ in 1..count {
        let dx = (random.next() - 0.5) * reach;
        let dy = (random.next() - 0.5) * reach;
        point = point + Point::new(dx, dy);
        points.push(point);
    }
    if closed {
        points.push(Point::ORIGIN);
    }
    points
}

impl Generator {
    pub fn new(random: Rc<Mulberry32>, prefix: &str, spread: f64) -> Generator {
        Generator {
            random,
            prefix: prefix.to_owned(),
            spread,
            created: 0,
        }
    }

    pub fn element(&mut self) -> Rc<Element> {
        let random = &self.random;
        let kind = *random.pick(&KINDS);
        let id = format!("{}{}", self.prefix, self.created);
        self.created += 1;
        // The arguments are evaluated in order, and the seed comes after them.
        let mut options = Options {
            id,
            kind,
            position: Point {
                x: random.next() * self.spread,
                y: random.next() * self.spread,
            },
            angle: if random.is_one_in(3) {
                random.next() * PI * 2.0
            } else {
                0.0
            },
            background_color: (*random.pick(&COLORS)).to_owned(),
            stroke_width: 1 + random.below(3),
            stroke_style: *random.pick(&STROKE_STYLES),
            roughness: random.below(3),
            roundness: random.is_one_in(2).then(|| roundness_of(kind)),
            size: (0.0, 0.0),
            points: Vec::new(),
        };
        match kind {
            Kind::Line => {
                let closed = random.is_one_in(2);
                let count = if closed { 3 } else { 2 } + random.below(4);
                options.points = path(random, count, 160.0, closed);
            }
            Kind::Arrow => {
                let count = 2 + random.below(3);
                options.points = path(random, count, 240.0, false);
            }
            Kind::Freedraw => {
                let count = 8 + random.below(24);
                let closed = random.is_one_in(2);
                options.points = path(random, count, 24.0, closed);
            }
            _ => {
                let width = 10.0 + random.next() * 190.0;
                let height = 10.0 + random.next() * 190.0;
                options.size = (width, height);
            }
        }
        if !options.points.is_empty() {
            options.size = size_of_points(&options.points);
        }
        Rc::new(Element::new(options))
    }
}
