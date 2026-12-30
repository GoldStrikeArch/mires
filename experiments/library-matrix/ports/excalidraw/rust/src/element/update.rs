//! The two ways to change an element: in place, and as a new version.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::{random, size_of_points, Element, Roundness, Shared};
use crate::geometry::Point;

/// Some properties of an element: a change to it, or one side of a delta.
#[derive(Clone, Default)]
pub struct Update {
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub angle: Option<f64>,
    pub points: Option<Shared<Point>>,
    pub background_color: Option<String>,
    pub stroke_width: Option<u32>,
    /// `Some(None)` makes the corners sharp.
    pub roundness: Option<Option<Roundness>>,
    pub group_ids: Option<Shared<String>>,
    pub index: Option<String>,
    pub is_deleted: Option<bool>,
    pub version: Option<u32>,
    pub version_nonce: Option<i32>,
}

/// Stores a value that is there and different.
fn set<T: Copy + PartialEq>(cell: &Cell<T>, value: Option<T>) -> bool {
    match value {
        Some(value) if value != cell.get() => {
            cell.set(value);
            true
        }
        _ => false,
    }
}

fn differs<T: PartialEq>(value: Option<&T>, current: &T) -> bool {
    value.is_some_and(|value| value != current)
}

// Like the package, never looks at the first point.
fn same_points(a: &[Point], b: &[Point]) -> bool {
    a.len() == b.len() && a.iter().zip(b).skip(1).rev().all(|(p, q)| p == q)
}

impl Element {
    /// `mutateElement`: changes the element itself, and its version if anything is different. Only
    /// gestures and the order use it, and they change nothing but geometry and the index.
    pub fn mutate(&self, update: Update) {
        let mut update = update;
        if let Some(points) = &update.points {
            let (width, height) = size_of_points(points);
            update.width.get_or_insert(width);
            update.height.get_or_insert(height);
        }
        let mut changed = set(&self.x, update.x);
        changed |= set(&self.y, update.y);
        changed |= set(&self.width, update.width);
        changed |= set(&self.height, update.height);
        changed |= set(&self.angle, update.angle);
        if let Some(points) = update.points {
            if !same_points(&self.points.borrow(), &points) {
                self.points.replace(points);
                changed = true;
            }
        }
        if update.index.is_some() && update.index != *self.index.borrow() {
            self.index.replace(update.index);
            changed = true;
        }
        if changed {
            self.version.set(self.version.get() + 1);
            self.version_nonce.set(random::integer());
        }
    }

    // Lists and a roundness count as a change even when they are equal, as objects do in the
    // package.
    fn is_changed_by(&self, update: &Update) -> bool {
        differs(update.x.as_ref(), &self.x.get())
            || differs(update.y.as_ref(), &self.y.get())
            || differs(update.width.as_ref(), &self.width.get())
            || differs(update.height.as_ref(), &self.height.get())
            || differs(update.angle.as_ref(), &self.angle.get())
            || update.points.is_some()
            || differs(update.background_color.as_ref(), &self.background_color)
            || differs(update.stroke_width.as_ref(), &self.stroke_width)
            || update
                .roundness
                .is_some_and(|roundness| roundness.is_some() || self.roundness.is_some())
            || update.group_ids.is_some()
            || (update.index.is_some() && update.index != *self.index.borrow())
            || differs(update.is_deleted.as_ref(), &self.is_deleted)
            || differs(update.version.as_ref(), &self.version.get())
            || differs(update.version_nonce.as_ref(), &self.version_nonce.get())
    }

    /// `newElementWith`: a new version of the element, or the element itself without a change.
    pub fn with(self: &Rc<Self>, update: Update) -> Rc<Element> {
        if !self.is_changed_by(&update) {
            return Rc::clone(self);
        }
        Rc::new(Element {
            x: Cell::new(update.x.unwrap_or(self.x.get())),
            y: Cell::new(update.y.unwrap_or(self.y.get())),
            width: Cell::new(update.width.unwrap_or(self.width.get())),
            height: Cell::new(update.height.unwrap_or(self.height.get())),
            angle: Cell::new(update.angle.unwrap_or(self.angle.get())),
            points: RefCell::new(update.points.unwrap_or_else(|| self.points())),
            index: RefCell::new(update.index.or_else(|| self.index.borrow().clone())),
            version: Cell::new(update.version.unwrap_or(self.version.get() + 1)),
            version_nonce: Cell::new(update.version_nonce.unwrap_or_else(random::integer)),
            background_color: update
                .background_color
                .unwrap_or_else(|| self.background_color.clone()),
            stroke_width: update.stroke_width.unwrap_or(self.stroke_width),
            roundness: update.roundness.unwrap_or(self.roundness),
            group_ids: update
                .group_ids
                .unwrap_or_else(|| Rc::clone(&self.group_ids)),
            is_deleted: update.is_deleted.unwrap_or(self.is_deleted),
            ..Element::clone(self)
        })
    }

    /// A copy with another index and the same version.
    pub fn with_index(&self, index: String) -> Element {
        Element {
            index: RefCell::new(Some(index)),
            ..self.clone()
        }
    }
}
