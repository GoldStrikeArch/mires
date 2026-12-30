//! The element half of a snapshot in element/store.ts.

use std::rc::Rc;

use mires::collections::HashMap;

use crate::element::{ElementMap, Update};

/// A snapshot of the elements that shares the copies of unchanged ones with the previous snapshot;
/// the previous snapshot itself if nothing changed.
pub fn capture(previous: &Rc<ElementMap>, elements: &ElementMap) -> Rc<ElementMap> {
    let mut changed = ElementMap::new();
    for element in previous.values() {
        if !elements.contains_key(&element.id) {
            let deleted = element.with(Update {
                is_deleted: Some(true),
                ..Update::default()
            });
            changed.insert(element.id.clone(), deleted);
        }
    }
    for element in elements.values() {
        let is_known = previous
            .get(&element.id)
            .is_some_and(|before| before.version.get() >= element.version.get());
        if !is_known {
            changed.insert(element.id.clone(), Rc::clone(element));
        }
    }
    if changed.is_empty() {
        return Rc::clone(previous);
    }
    let mut snapshot = HashMap::new();
    for element in previous.values() {
        snapshot.insert(element.id.clone(), Rc::clone(element));
    }
    for element in changed.values() {
        snapshot.insert(element.id.clone(), Rc::new(element.deep_copy()));
    }
    Rc::new(snapshot)
}
