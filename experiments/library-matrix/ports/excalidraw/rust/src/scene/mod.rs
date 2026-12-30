//! element/Scene.ts: the elements in their z-order, deleted ones included, and the maps over them.

mod order;
mod order_key;
mod selection;
pub mod zindex;

use std::rc::Rc;

use crate::element::{random, to_map, Element, ElementMap, Update};

pub use order::{compare_by_index, sync_moved};
pub use selection::{elements_in_group, selected_elements, Selection};

#[derive(Default)]
pub struct Scene {
    elements: Vec<Rc<Element>>,
    by_id: ElementMap,
    visible: Vec<Rc<Element>>,
    /// Built as in the package, where only bindings read it.
    visible_by_id: ElementMap,
    /// A new number after every change.
    nonce: i32,
}

impl Scene {
    pub fn new(elements: Vec<Rc<Element>>) -> Scene {
        let mut scene = Scene::default();
        scene.replace_all(elements);
        scene
    }

    /// All elements, deleted ones included.
    pub fn elements(&self) -> &[Rc<Element>] {
        &self.elements
    }

    pub fn by_id(&self) -> &ElementMap {
        &self.by_id
    }

    /// The elements that are not deleted.
    pub fn visible(&self) -> &[Rc<Element>] {
        &self.visible
    }

    pub fn trigger_update(&mut self) {
        self.nonce = random::integer();
    }

    pub fn replace_all(&mut self, elements: Vec<Rc<Element>>) {
        order::sync_invalid(&elements);
        self.elements = elements;
        self.by_id = to_map(&self.elements);
        self.visible = self
            .elements
            .iter()
            .filter(|element| !element.is_deleted)
            .cloned()
            .collect();
        self.visible_by_id = to_map(&self.visible);
        self.trigger_update();
    }

    pub fn insert_at(&mut self, element: Rc<Element>, position: usize) {
        let (before, after) = self.elements.split_at(position);
        let elements = [before, std::slice::from_ref(&element), after].concat();
        sync_moved(&elements, &to_map([&element]));
        self.replace_all(elements);
    }

    pub fn insert(&mut self, element: Rc<Element>) {
        self.insert_at(element, self.elements.len());
    }

    pub fn position_of(&self, id: &str) -> Option<usize> {
        self.elements.iter().position(|element| *element.id == *id)
    }

    pub fn mutate(&mut self, element: &Element, update: Update) {
        let version = element.version.get();
        element.mutate(update);
        if self.by_id.contains_key(&element.id) && element.version.get() != version {
            self.trigger_update();
        }
    }
}
