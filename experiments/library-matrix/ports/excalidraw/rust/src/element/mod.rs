//! Elements: what they are, how they change, and where they are.

mod bounds;
mod cache;
mod hit_test;
pub mod random;
pub mod rough;
mod shape;
mod update;

use std::cell::{Cell, Ref, RefCell};
use std::rc::Rc;

use mires::collections::HashMap;

use crate::geometry::Point;

pub use bounds::{common_bounds, curve_bounds, rough_options};
pub use update::Update;

/// Elements, copies and deltas share the same list.
pub type Shared<T> = Rc<Vec<T>>;

/// Elements by id, in the order of insertion: a JavaScript `Map`.
pub type ElementMap = HashMap<String, Rc<Element>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Rectangle,
    Diamond,
    Ellipse,
    Line,
    Arrow,
    Freedraw,
    /// The box that a pointer draws to select elements.
    Selection,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Rectangle => "rectangle",
            Kind::Diamond => "diamond",
            Kind::Ellipse => "ellipse",
            Kind::Line => "line",
            Kind::Arrow => "arrow",
            Kind::Freedraw => "freedraw",
            Kind::Selection => "selection",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeStyle {
    Solid,
    Dashed,
    Dotted,
}

impl StrokeStyle {
    pub fn name(self) -> &'static str {
        match self {
            StrokeStyle::Solid => "solid",
            StrokeStyle::Dashed => "dashed",
            StrokeStyle::Dotted => "dotted",
        }
    }
}

/// How the corners are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Roundness {
    Proportional,
    Adaptive,
}

impl Roundness {
    /// The package's number for it.
    pub fn code(self) -> u32 {
        match self {
            Roundness::Proportional => 2,
            Roundness::Adaptive => 3,
        }
    }
}

/// An element that the scene, its maps and a gesture share. A gesture changes geometry in place, and
/// a reordering the index, so those fields are cells; any other change makes a new element.
#[derive(Clone)]
pub struct Element {
    pub id: String,
    pub kind: Kind,
    pub x: Cell<f64>,
    pub y: Cell<f64>,
    pub width: Cell<f64>,
    pub height: Cell<f64>,
    pub angle: Cell<f64>,
    points: RefCell<Shared<Point>>,
    index: RefCell<Option<String>>,
    pub version: Cell<u32>,
    pub version_nonce: Cell<i32>,
    pub stroke_color: String,
    pub background_color: String,
    pub fill_style: &'static str,
    pub stroke_width: u32,
    pub stroke_style: StrokeStyle,
    pub roughness: u32,
    pub opacity: u32,
    pub roundness: Option<Roundness>,
    pub group_ids: Shared<String>,
    pub seed: i32,
    pub is_deleted: bool,
    cache: cache::Cache,
}

/// What the caller of [`Element::new`] chooses.
pub struct Options {
    pub id: String,
    pub kind: Kind,
    pub position: Point,
    pub size: (f64, f64),
    pub angle: f64,
    pub background_color: String,
    pub stroke_width: u32,
    pub stroke_style: StrokeStyle,
    pub roughness: u32,
    pub roundness: Option<Roundness>,
    /// Relative to the position; empty for boxes.
    pub points: Vec<Point>,
}

impl Element {
    pub fn new(options: Options) -> Element {
        Element {
            id: options.id,
            kind: options.kind,
            x: Cell::new(options.position.x),
            y: Cell::new(options.position.y),
            width: Cell::new(options.size.0),
            height: Cell::new(options.size.1),
            angle: Cell::new(options.angle),
            points: RefCell::new(Rc::new(options.points)),
            index: RefCell::new(None),
            version: Cell::new(1),
            version_nonce: Cell::new(0),
            stroke_color: "#1e1e1e".to_owned(),
            background_color: options.background_color,
            fill_style: "solid",
            stroke_width: options.stroke_width,
            stroke_style: options.stroke_style,
            roughness: options.roughness,
            opacity: 100,
            roundness: options.roundness,
            group_ids: Rc::default(),
            seed: random::integer(),
            is_deleted: false,
            cache: cache::Cache::default(),
        }
    }

    pub fn position(&self) -> Point {
        Point::new(self.x.get(), self.y.get())
    }

    pub fn points(&self) -> Shared<Point> {
        Rc::clone(&self.points.borrow())
    }

    pub fn index(&self) -> Option<Ref<'_, str>> {
        Ref::filter_map(self.index.borrow(), |index| index.as_deref()).ok()
    }

    pub fn is_linear(&self) -> bool {
        matches!(self.kind, Kind::Line | Kind::Arrow)
    }

    pub fn has_points(&self) -> bool {
        self.is_linear() || self.kind == Kind::Freedraw
    }

    pub fn is_in_group(&self, group_id: &str) -> bool {
        self.group_ids.iter().any(|id| id == group_id)
    }

    pub fn is_transparent(&self) -> bool {
        let color = &self.background_color;
        (color.len() == 5 && color.ends_with('0'))
            || (color.len() == 9 && color.ends_with("00"))
            || color == "transparent"
    }

    /// A copy that shares no list with the element.
    pub fn deep_copy(&self) -> Element {
        Element {
            points: RefCell::new(Rc::new(self.points.borrow().to_vec())),
            group_ids: Rc::new(self.group_ids.to_vec()),
            ..self.clone()
        }
    }
}

pub fn to_map<'a>(elements: impl IntoIterator<Item = &'a Rc<Element>>) -> ElementMap {
    elements
        .into_iter()
        .map(|element| (element.id.clone(), Rc::clone(element)))
        .collect()
}

/// Snapshot the handles in map insertion order, including deleted elements.
pub fn map_values(elements: &ElementMap) -> Vec<Rc<Element>> {
    let mut values = Vec::with_capacity(elements.len());
    for element in elements.values() {
        values.push(Rc::clone(element));
    }
    values
}

/// The width and the height of the box around the points.
pub fn size_of_points(points: &[Point]) -> (f64, f64) {
    let bounds = crate::geometry::Bounds::of_points(points.iter().copied());
    (bounds.width(), bounds.height())
}
