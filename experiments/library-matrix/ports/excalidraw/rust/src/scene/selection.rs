//! element/selection.ts and element/groups.ts: which elements and groups are selected.

use std::rc::Rc;

use mires::collections::{HashMap, HashSet};

use crate::element::Element;

pub type Ids = HashSet<String>;

#[derive(Clone, Default)]
pub struct Selection {
    pub element_ids: Rc<Ids>,
    /// A group is `false` here when only one element of it is left.
    group_ids: HashMap<String, bool>,
}

/// The selected ones of `elements`, in their order.
pub fn selected_elements(elements: &[Rc<Element>], ids: &Ids) -> Vec<Rc<Element>> {
    elements
        .iter()
        .filter(|element| ids.contains(&element.id))
        .cloned()
        .collect()
}

pub fn elements_in_group(elements: &[Rc<Element>], group_id: &str) -> Vec<Rc<Element>> {
    elements
        .iter()
        .filter(|element| element.is_in_group(group_id))
        .cloned()
        .collect()
}

fn merge(a: &Ids, b: Ids) -> Ids {
    let mut merged = a.clone();
    merged.extend(b);
    merged
}

impl Selection {
    /// Selects these elements, and everything in the outermost groups that they are in.
    pub fn of_elements(ids: Ids, visible: &[Rc<Element>], previous: &Selection) -> Selection {
        let keep = |next: Ids| {
            if *previous.element_ids == next {
                Rc::clone(&previous.element_ids)
            } else {
                Rc::new(next)
            }
        };
        let mut group_ids = HashMap::new();
        let selected = selected_elements(visible, &ids);
        if selected.is_empty() {
            return Selection {
                element_ids: keep(ids),
                group_ids,
            };
        }
        for element in &selected {
            if let Some(group_id) = element.group_ids.last() {
                group_ids.insert(group_id.clone(), true);
            }
        }
        let mut in_groups = Ids::new();
        let mut members: HashMap<String, Vec<String>> = HashMap::new();
        for element in visible {
            let group_id = element
                .group_ids
                .iter()
                .find(|id| group_ids.contains_key(id));
            if let Some(group_id) = group_id {
                in_groups.insert(element.id.clone());
                members
                    .entry(group_id.clone())
                    .or_default()
                    .push(element.id.clone());
            }
        }
        for (group_id, ids) in &members {
            // One element is not a group.
            if ids.len() < 2 {
                if let Some(is_selected) = group_ids.get_mut(&group_id) {
                    *is_selected = false;
                }
            }
        }
        Selection {
            element_ids: keep(merge(&ids, in_groups)),
            group_ids,
        }
    }

    /// `selectGroup`: selects a whole group and nothing else as a group.
    pub fn with_group(&self, group_id: &str, visible: &[Rc<Element>]) -> Selection {
        let members: Ids = visible
            .iter()
            .filter(|element| element.is_in_group(group_id))
            .map(|element| element.id.clone())
            .collect();
        if members.len() < 2 {
            return Selection {
                element_ids: Rc::clone(&self.element_ids),
                group_ids: HashMap::new(),
            };
        }
        Selection {
            element_ids: Rc::new(merge(&self.element_ids, members)),
            group_ids: HashMap::from_iter([(group_id.to_owned(), true)]),
        }
    }

    pub fn selected_groups(&self) -> Vec<String> {
        self.group_ids
            .iter()
            .filter(|(_, &is_selected)| is_selected)
            .map(|(group_id, _)| group_id.to_owned())
            .collect()
    }

    pub fn has_group(&self, group_id: &str) -> bool {
        self.group_ids.get(group_id).copied().unwrap_or(false)
    }
}
