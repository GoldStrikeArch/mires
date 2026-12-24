//! `changes/{index,apply,utils}.ts` of `@xyflow/system`.

use std::collections::HashMap;
use std::collections::HashSet;
use std::rc::Rc;

use crate::model::{FlowEdge, FlowNode, NodeData, XyPosition};
use crate::ordered_map::OrderedMap;
use crate::shared::Shared;

#[derive(Clone, Copy)]
enum ChangeKind {
    Add,
    Position,
    Select,
    Data,
    Remove,
}

pub enum ChangeAction<E> {
    Add(Shared<E>),
    Position {
        position: XyPosition,
        dragging: bool,
    },
    Select(bool),
    Data(NodeData),
    Remove,
}

pub struct Change<E> {
    pub id: String,
    pub action: ChangeAction<E>,
}

/// A node or an edge.
pub trait Element: Clone + 'static {
    fn id(&self) -> &str;
    fn apply(&mut self, action: &ChangeAction<Self>);
}

impl Element for FlowNode {
    fn id(&self) -> &str {
        &self.id
    }

    fn apply(&mut self, action: &ChangeAction<Self>) {
        match action {
            ChangeAction::Select(selected) => self.selected = Some(*selected),
            ChangeAction::Position { position, dragging } => {
                self.position = *position;
                self.dragging = Some(*dragging);
            }
            ChangeAction::Data(data) => self.data = Rc::new(data.clone()),
            ChangeAction::Add(_) | ChangeAction::Remove => {}
        }
    }
}

impl Element for FlowEdge {
    fn id(&self) -> &str {
        &self.id
    }

    fn apply(&mut self, action: &ChangeAction<Self>) {
        if let ChangeAction::Select(selected) = action {
            self.selected = Some(*selected);
        }
    }
}

pub struct Changeset<E> {
    change_kinds: [bool; 5],
    change_map: HashMap<String, Vec<ChangeAction<E>>>,
    add_changes: OrderedMap<Shared<E>>,
}

impl<E: Element> Changeset<E> {
    pub fn new(changes: Vec<Change<E>>) -> Self {
        let mut changeset = Self {
            change_kinds: [false; 5],
            change_map: HashMap::new(),
            add_changes: OrderedMap::new(),
        };
        changeset.add(changes);
        changeset
    }

    pub fn add(&mut self, changes: Vec<Change<E>>) {
        for Change { id, action } in changes {
            let kind = match action {
                ChangeAction::Add(_) => ChangeKind::Add,
                ChangeAction::Position { .. } => ChangeKind::Position,
                ChangeAction::Select(_) => ChangeKind::Select,
                ChangeAction::Data(_) => ChangeKind::Data,
                ChangeAction::Remove => ChangeKind::Remove,
            };
            self.change_kinds[kind as usize] = true;
            if let ChangeAction::Add(item) = action {
                self.add_changes.insert(id, item);
            } else if let Some(existing) = self.change_map.get_mut(&id) {
                existing.push(action);
            } else {
                self.change_map.insert(id, vec![action]);
            }
        }
    }

    fn for_element(&self, id: &str) -> &[ChangeAction<E>] {
        self.change_map.get(id).map_or(&[], Vec::as_slice)
    }

    fn new_elements(&self) -> Vec<Shared<E>> {
        self.add_changes.values().cloned().collect()
    }

    pub fn apply_to(&self, previous: &[Shared<E>]) -> Vec<Shared<E>> {
        let mut elements = Vec::new();
        let added = self.new_elements();
        let mut added_ids: HashSet<String> = added
            .iter()
            .map(|element| element.id().to_owned())
            .collect();
        for element in previous {
            self.apply_to_element(element, &mut elements, &mut added_ids);
        }
        for element in &added {
            if added_ids.contains(element.id()) {
                self.apply_to_element(element, &mut elements, &mut added_ids);
            }
        }
        elements
    }

    fn apply_to_element(
        &self,
        element: &Shared<E>,
        elements: &mut Vec<Shared<E>>,
        added_ids: &mut HashSet<String>,
    ) {
        added_ids.remove(element.id());
        let changes = self.for_element(element.id());
        if changes.is_empty() {
            elements.push(element.clone());
            return;
        }
        let mut updated = E::clone(element);
        for change in changes {
            if matches!(change, ChangeAction::Remove) {
                return;
            }
            updated.apply(change);
        }
        elements.push(Shared::new(updated));
    }
}

/// The changes that make the elements with these ids the selected ones.
pub fn selection_changes<'a, E: Element>(
    elements: impl Iterator<Item = (&'a String, Option<bool>)>,
    selected_ids: &HashSet<String>,
) -> Vec<Change<E>> {
    let mut changes = Vec::new();
    for (id, selected) in elements {
        let will_be_selected = selected_ids.contains(id);
        if !(selected.is_none() && !will_be_selected) && selected != Some(will_be_selected) {
            changes.push(Change {
                id: id.clone(),
                action: ChangeAction::Select(will_be_selected),
            });
        }
    }
    changes
}
