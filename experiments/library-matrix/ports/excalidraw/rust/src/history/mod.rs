//! Undo and redo over the element deltas, as in history.mjs of the reference.

mod delta;
mod side;
mod snapshot;

use std::rc::Rc;

use crate::element::{map_values, ElementMap};
use crate::scene::Scene;
use delta::Changes;
use snapshot::capture;

pub struct History {
    snapshot: Rc<ElementMap>,
    undo_stack: Vec<Changes>,
    redo_stack: Vec<Changes>,
}

/// Goes through the entries of one stack until something shows, and puts their inverse on the other
/// stack.
fn travel(
    scene: &mut Scene,
    snapshot: &mut Rc<ElementMap>,
    from: &mut Vec<Changes>,
    to: &mut Vec<Changes>,
) -> bool {
    let mut latest_elements = None;
    while let Some(changes) = from.pop() {
        let elements = latest_elements.as_ref().unwrap_or(scene.by_id());
        let (next, is_visible) = changes.apply_to(elements);
        let next_snapshot = capture(snapshot, &next);
        let latest = changes.apply_latest(snapshot, &next_snapshot);
        to.push(if latest.is_empty() { changes } else { latest }.inverse());
        *snapshot = next_snapshot;
        latest_elements = Some(next);
        if is_visible {
            break;
        }
    }
    let Some(elements) = latest_elements else {
        return false;
    };
    scene.replace_all(map_values(&elements));
    true
}

impl History {
    pub fn new(scene: &Scene) -> History {
        History {
            snapshot: capture(&Rc::default(), scene.by_id()),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
        }
    }

    pub fn record(&mut self, scene: &Scene) {
        let next = capture(&self.snapshot, scene.by_id());
        if Rc::ptr_eq(&next, &self.snapshot) {
            return;
        }
        let changes = Changes::between(&self.snapshot, &next);
        self.snapshot = next;
        if !changes.is_empty() {
            self.undo_stack.push(changes.inverse());
            self.redo_stack.clear();
        }
    }

    pub fn undo(&mut self, scene: &mut Scene) -> bool {
        travel(
            scene,
            &mut self.snapshot,
            &mut self.undo_stack,
            &mut self.redo_stack,
        )
    }

    pub fn redo(&mut self, scene: &mut Scene) -> bool {
        travel(
            scene,
            &mut self.snapshot,
            &mut self.redo_stack,
            &mut self.undo_stack,
        )
    }

    /// The lengths of the undo and the redo stack.
    pub fn depth(&self) -> (usize, usize) {
        (self.undo_stack.len(), self.redo_stack.len())
    }
}
