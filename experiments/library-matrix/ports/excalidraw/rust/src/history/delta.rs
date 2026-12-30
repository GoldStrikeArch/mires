//! The element half of element/delta.ts: what changed between two states of the scene, in both
//! directions, and how to apply it to a later state.

use std::rc::Rc;

use mires::collections::{HashMap, HashSet};

use super::side::{differences, everything, is_inner_different, refreshed};
use crate::element::{map_values, random, to_map, Element, ElementMap, Update};
use crate::scene::{compare_by_index, sync_moved, Scene};

/// The properties before and after a change.
#[derive(Clone)]
struct Delta {
    deleted: Update,
    inserted: Update,
}

/// Deltas by element. Which map an element is in depends on what happens to `is_deleted`.
#[derive(Default)]
pub struct Changes {
    added: HashMap<String, Delta>,
    removed: HashMap<String, Delta>,
    updated: HashMap<String, Delta>,
}

#[derive(Default)]
struct Flags {
    /// Does anything show?
    is_visible: bool,
    /// Did an index change?
    is_reordered: bool,
}

/// The other side of a delta that creates or removes an element.
fn gone(version: u32) -> Update {
    Update {
        is_deleted: Some(true),
        version: Some(version),
        version_nonce: Some(random::integer()),
        ..Update::default()
    }
}

fn present(element: &Element) -> Update {
    Update {
        is_deleted: Some(false),
        ..everything(element)
    }
}

/// Would the change show? A new index alone does not.
fn is_visible_change(element: &Element, side: &Update) -> bool {
    match (element.is_deleted, side.is_deleted) {
        (true, Some(false)) | (false, Some(true)) => true,
        (true, _) => false,
        (false, _) => {
            let without_index = Update {
                index: None,
                ..side.clone()
            };
            is_inner_different(&everything(element), &without_index)
        }
    }
}

impl Delta {
    fn inverse(&self) -> Delta {
        Delta {
            deleted: self.inserted.clone(),
            inserted: self.deleted.clone(),
        }
    }

    fn apply(&self, element: &Rc<Element>, flags: &mut Flags) -> Rc<Element> {
        // A change that is undone is a new change, so it gets a version of its own.
        let side = Update {
            version: None,
            version_nonce: None,
            ..self.inserted.clone()
        };
        if !flags.is_visible {
            flags.is_visible = is_visible_change(element, &side);
        }
        if !flags.is_reordered {
            flags.is_reordered = self.deleted.index != self.inserted.index;
        }
        element.with(side)
    }
}

/// Sorts the elements by their index and repairs the indices of the changed ones that moved.
fn reorder(elements: ElementMap, changed: &HashSet<String>, flags: &mut Flags) -> ElementMap {
    if !flags.is_reordered {
        return elements;
    }
    let unordered = map_values(&elements);
    let mut ordered = unordered.clone();
    ordered.sort_by(compare_by_index);
    let moved = to_map(
        unordered
            .iter()
            .zip(&ordered)
            .filter(|(element, other)| !Rc::ptr_eq(element, other) && changed.contains(&element.id))
            .map(|(element, _)| element),
    );
    if !moved.is_empty() {
        flags.is_visible = true;
    }
    sync_moved(&ordered, &moved);
    to_map(&ordered)
}

impl Changes {
    pub fn between(previous: &ElementMap, next: &ElementMap) -> Changes {
        let mut changes = Changes::default();
        for element in previous.values() {
            if !next.contains_key(&element.id) {
                let delta = Delta {
                    inserted: gone(element.version.get() + 1),
                    deleted: present(element),
                };
                changes.removed.insert(element.id.clone(), delta);
            }
        }
        for element in next.values() {
            let Some(before) = previous.get(&element.id) else {
                let delta = Delta {
                    deleted: gone(element.version.get() - 1),
                    inserted: present(element),
                };
                changes.added.insert(element.id.clone(), delta);
                continue;
            };
            if before.version_nonce != element.version_nonce {
                let delta = Delta {
                    deleted: differences(before, element),
                    inserted: differences(element, before),
                };
                changes
                    .kind(before.is_deleted, element.is_deleted)
                    .insert(element.id.clone(), delta);
            }
        }
        changes
    }

    fn kind(&mut self, was_deleted: bool, is_deleted: bool) -> &mut HashMap<String, Delta> {
        match (was_deleted, is_deleted) {
            (true, false) => &mut self.added,
            (false, true) => &mut self.removed,
            _ => &mut self.updated,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.updated.is_empty()
    }

    fn deltas(&self) -> impl Iterator<Item = (&str, &Delta)> {
        [&self.added, &self.removed, &self.updated]
            .into_iter()
            .flat_map(HashMap::iter)
    }

    /// The changes that lead back.
    pub fn inverse(&self) -> Changes {
        let inverse = |deltas: &HashMap<String, Delta>| {
            deltas
                .iter()
                .map(|(id, delta)| (id.to_owned(), delta.inverse()))
                .collect()
        };
        Changes {
            added: inverse(&self.removed),
            removed: inverse(&self.added),
            updated: inverse(&self.updated),
        }
    }

    /// Updates both sides of each delta to the elements before and after it was applied.
    pub fn apply_latest(&self, previous: &ElementMap, next: &ElementMap) -> Changes {
        let mut changes = Changes::default();
        let latest = |side: &Update, elements: &ElementMap, id: &str| match elements.get(id) {
            Some(element) => refreshed(side, element),
            None => side.clone(),
        };
        for (id, delta) in self.deltas() {
            let delta = Delta {
                deleted: latest(&delta.deleted, previous, id),
                inserted: latest(&delta.inserted, next, id),
            };
            if is_inner_different(&delta.deleted, &delta.inserted) {
                let was_deleted = delta.deleted.is_deleted == Some(true);
                let is_deleted = delta.inserted.is_deleted == Some(true);
                changes
                    .kind(was_deleted, is_deleted)
                    .insert(id.to_owned(), delta);
            }
        }
        changes
    }

    /// Applies the changes to new versions of the elements. Also tells whether anything shows. The
    /// scene keeps its deleted elements, so every element of a delta is there.
    pub fn apply_to(&self, elements: &ElementMap) -> (ElementMap, bool) {
        let mut next = elements.clone();
        let mut flags = Flags::default();
        let mut changed = HashSet::new();
        for (id, delta) in self.deltas() {
            if let Some(element) = next.get_mut(id) {
                *element = delta.apply(element, &mut flags);
                changed.insert(id.to_owned());
            }
        }
        let next = reorder(next, &changed, &mut flags);
        // The package makes a scene here to update bindings with. There are none, but it also
        // checks all indices and takes a random number for its nonce.
        Scene::new(map_values(&next));
        (next, flags.is_visible)
    }
}
