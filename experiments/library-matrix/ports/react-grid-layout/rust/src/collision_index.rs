//! core/interaction/DragCollisionIndex.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::Rc;

use crate::collision::{collides, Axis};
use crate::model::{CompactType, Item, LayoutItem};

struct IndexEntry {
    item: Item,
    /// Where `sorted` has the entry.
    index: usize,
    max_end: f64,
}

/// The items sorted along the compaction axis, with the largest end up to each of them, so that a
/// search can start behind the items that end too early.
pub struct CollisionIndex {
    axis: Axis,
    is_sorted: bool,
    is_searchable: bool,
    /// In the order of the layout. The other fields refer to entries by their place here.
    entries: Vec<IndexEntry>,
    sorted: Vec<usize>,
    /// Keyed by the address of an item that `entries` keeps alive.
    by_item: HashMap<*const LayoutItem, Vec<usize>>,
}

/// A coordinate that is not finite breaks the order that binary search needs.
fn has_finite_position(item: &LayoutItem) -> bool {
    item.x.get().is_finite() && item.y.get().is_finite()
}

impl CollisionIndex {
    pub fn new(layout: &[Item], kind: CompactType) -> Self {
        let is_sorted = kind != CompactType::Free;
        let mut index = Self {
            axis: if kind == CompactType::Horizontal {
                Axis::Horizontal
            } else {
                Axis::Vertical
            },
            is_sorted,
            is_searchable: is_sorted && layout.iter().all(|item| has_finite_position(item)),
            entries: Vec::with_capacity(layout.len()),
            sorted: (0..layout.len()).collect(),
            by_item: HashMap::new(),
        };
        for (order, item) in layout.iter().enumerate() {
            index.entries.push(IndexEntry {
                item: Rc::clone(item),
                index: order,
                max_end: 0.0,
            });
            index
                .by_item
                .entry(Rc::as_ptr(item))
                .or_default()
                .push(order);
        }
        if is_sorted {
            index.sort_along_axis();
        }
        index.refresh(0, layout.len());
        index
    }

    fn sort_along_axis(&mut self) {
        let Self {
            axis,
            entries,
            sorted,
            ..
        } = self;
        sorted.sort_by(|&a, &b| axis.compare(&entries[a].item, &entries[b].item));
    }

    /// Recomputes from `start`; past `shifted`, stops once the maxima agree.
    fn refresh(&mut self, start: usize, shifted: usize) {
        let mut max_end = match start {
            0 => f64::NEG_INFINITY,
            _ => self.entries[self.sorted[start - 1]].max_end,
        };
        for (index, &order) in self.sorted.iter().enumerate().skip(start) {
            let entry = &mut self.entries[order];
            max_end = max_end.max(self.axis.end(&entry.item));
            if index > shifted && entry.max_end == max_end {
                return;
            }
            entry.max_end = max_end;
            entry.index = index;
        }
    }

    /// Puts `copy` in the places of `item`.
    pub fn replace(&mut self, item: &Item, copy: &Item, slots: &mut [Item]) {
        let Some(occurrences) = self.by_item.remove(&Rc::as_ptr(item)) else {
            return;
        };
        for &order in &occurrences {
            self.entries[order].item = Rc::clone(copy);
            slots[order] = Rc::clone(copy);
        }
        self.by_item.insert(Rc::as_ptr(copy), occurrences);
    }

    /// Repairs the index after `item` has moved.
    pub fn update(&mut self, item: &Item) {
        self.is_searchable &= has_finite_position(item);
        if !self.is_sorted {
            return;
        }
        let Some(occurrences) = self.by_item.get(&Rc::as_ptr(item)).cloned() else {
            return;
        };
        if self.is_searchable {
            self.reinsert(item, &occurrences);
        } else {
            self.sorted.sort_unstable();
            self.sort_along_axis();
            self.refresh(0, self.sorted.len());
        }
    }

    fn reinsert(&mut self, item: &LayoutItem, occurrences: &[usize]) {
        let mut start = self.sorted.len();
        let mut end = 0;
        for &order in occurrences.iter().rev() {
            let index = self.entries[order].index;
            start = start.min(index);
            end = end.max(index);
            self.sorted.remove(index);
        }
        for &order in occurrences {
            let slot = self.sorted.partition_point(|&other| {
                let sign = self.axis.compare(&self.entries[other].item, item);
                sign.then(other.cmp(&order)) == Ordering::Less
            });
            self.sorted.insert(slot, order);
            start = start.min(slot);
            end = end.max(slot);
        }
        self.refresh(start, end + occurrences.len());
    }

    fn hits<'a>(&'a self, item: &'a LayoutItem) -> impl Iterator<Item = usize> + 'a {
        let start = self.axis.pos(item);
        let end = self.axis.end(item);
        let first = if self.is_searchable && start.is_finite() && !end.is_nan() {
            self.sorted
                .partition_point(|&order| self.entries[order].max_end <= start)
        } else {
            0
        };
        self.sorted[first..]
            .iter()
            .copied()
            .take_while(move |&order| {
                !(self.is_searchable && self.axis.pos(&self.entries[order].item) >= end)
            })
            .filter(move |&order| collides(&self.entries[order].item, item))
    }

    /// The collisions in sorted order. Later moves only repair the index.
    pub fn collisions(&self, item: &LayoutItem) -> Vec<Item> {
        self.hits(item)
            .map(|order| Rc::clone(&self.entries[order].item))
            .collect()
    }

    /// The first collision in the order of the layout.
    pub fn first(&self, item: &LayoutItem) -> Option<&Item> {
        self.hits(item).min().map(|order| &self.entries[order].item)
    }
}
