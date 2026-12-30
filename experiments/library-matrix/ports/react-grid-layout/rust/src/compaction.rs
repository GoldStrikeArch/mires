//! core/compaction/classic and core/compactors.

use std::collections::HashMap;
use std::rc::Rc;

use crate::collision::{advance_rows, bottom, clone_layout, collides, normalize, statics, Axis};
use crate::lane_index::{covers, is_worthwhile, LaneIndex};
use crate::model::{CompactType, Compactor, Item, Layout, LayoutItem};
use crate::shared::Shared;

/// One pass over a layout, sorted along the axis; the items are placed one after another.
struct CompactionPass<'a> {
    axis: Axis,
    cols: f64,
    sorted: &'a [Item],
    /// The items placed so far.
    compare_with: Vec<Item>,
    has_statics: bool,
    first_indices: HashMap<&'a str, usize>,
    /// Indexes `compare_with`.
    placed: Option<LaneIndex>,
    /// Indexes the movable items of `sorted`.
    pending: Option<LaneIndex>,
}

impl<'a> CompactionPass<'a> {
    /// `compare_with` has the static items, in the order of the layout.
    fn new(axis: Axis, cols: f64, compare_with: Vec<Item>, sorted: &'a [Item]) -> Self {
        let has_statics = !compare_with.is_empty();
        let mut first_indices = HashMap::new();
        for (index, item) in sorted.iter().enumerate() {
            first_indices.entry(&*item.i).or_insert(index);
        }
        let is_indexed = covers(sorted, cols) && is_worthwhile(sorted, axis);
        let index_of = |items: &[Item], indices: &mut dyn Iterator<Item = usize>| {
            let mut index = LaneIndex::new(axis, sorted.len());
            indices.for_each(|n| index.add(items, n));
            index
        };
        let placed = is_indexed.then(|| index_of(&compare_with, &mut (0..compare_with.len())));
        let pending = (is_indexed && has_statics).then(|| {
            index_of(
                sorted,
                &mut (0..sorted.len()).filter(|&n| !sorted[n].is_static),
            )
        });
        Self {
            axis,
            cols,
            sorted,
            compare_with,
            has_statics,
            first_indices,
            placed,
            pending,
        }
    }

    fn index_of(&self, item: &LayoutItem) -> usize {
        self.first_indices[&*item.i]
    }

    fn place(&mut self, item: &Item, max_y: f64) {
        self.compact_item(item, max_y);
        self.compare_with.push(Rc::clone(item));
        if let Some(placed) = &mut self.placed {
            placed.add(&self.compare_with, self.compare_with.len() - 1);
        }
    }

    fn compact_item(&mut self, item: &Item, max_y: f64) {
        item.x.set(item.x.get().max(0.0));
        item.y.set(item.y.get().max(0.0));
        if self.axis == Axis::Vertical {
            item.y.set(item.y.get().min(max_y));
        }
        self.move_toward_origin(item, self.axis);
        while let Some(blocker) = self.blocker_of(item) {
            let move_to = self.axis.end(blocker);
            self.resolve_collision(item, move_to, self.index_of(item));
            if self.axis == Axis::Horizontal {
                self.wrap_overflow(item);
            }
        }
        self.axis.set_pos(item, self.axis.pos(item).max(0.0));
    }

    fn blocker_of(&self, item: &LayoutItem) -> Option<&Item> {
        match &self.placed {
            Some(placed) => placed.first_collision(&self.compare_with, item),
            None => self.compare_with.iter().find(|other| collides(other, item)),
        }
    }

    /// Puts `item` at `move_to` after pushing the later items it would hit out of the way. Those are
    /// items of the input layout, which are compacted after this one.
    fn resolve_collision(&mut self, item: &Item, move_to: f64, item_index: usize) {
        let axis = self.axis;
        let sorted = self.sorted;
        let is_tracked = Rc::ptr_eq(&sorted[item_index], item);
        if let Some(pending) = self.pending.as_mut().filter(|_| is_tracked) {
            pending.remove(sorted, item_index);
        }
        axis.set_pos(item, axis.pos(item) + 1.0);
        let pushed_to = move_to + axis.size(item);
        if let Some(pending) = &mut self.pending {
            for index in pending.collisions_after(sorted, item, item_index) {
                self.push_later(item, &sorted[index], pushed_to);
            }
        } else {
            for other in &sorted[item_index + 1..] {
                if !self.has_statics && other.y.get() > item.bottom() {
                    break;
                }
                self.push_later(item, other, pushed_to);
            }
        }
        axis.set_pos(item, move_to);
        if let Some(pending) = self.pending.as_mut().filter(|_| is_tracked) {
            pending.add(sorted, item_index);
        }
    }

    fn push_later(&mut self, item: &LayoutItem, other: &Item, move_to: f64) {
        if !other.is_static && collides(item, other) {
            self.resolve_collision(other, move_to, self.index_of(other));
        }
    }

    /// Moves the item one unit at a time towards 0 until it collides.
    fn move_toward_origin(&self, item: &LayoutItem, along: Axis) {
        let start = along.pos(item);
        if start <= 0.0 || self.blocker_of(item).is_some() {
            return;
        }
        let stop = match &self.placed {
            Some(placed) => placed.stop_position(&self.compare_with, item),
            None => {
                let steps = self.compare_with.iter().fold(start.ceil(), |steps, other| {
                    reach_steps(item, other, along, start, steps)
                });
                start - steps
            }
        };
        along.set_pos(item, stop);
    }

    /// Wraps an item that no longer fits its row to a later one.
    fn wrap_overflow(&self, item: &LayoutItem) {
        if item.right() <= self.cols {
            return;
        }
        item.x.set(self.cols - item.w.get());
        let previous = item.y.get();
        item.y.set(previous + 1.0);
        let mut blocker = self.blocker_of(item);
        if blocker.is_some() {
            let raw_stop = self.push_row(item);
            let stop = if raw_stop + 1.0 > raw_stop {
                raw_stop
            } else {
                f64::INFINITY
            };
            while let Some(hit) =
                blocker.filter(|hit| item.y.get() < stop && hit.right() + item.w.get() > self.cols)
            {
                let next = stop.min(row_past(item.y.get(), hit));
                if next <= item.y.get() {
                    break;
                }
                item.y.set(next);
                blocker = self.blocker_of(item);
            }
        }
        if item.y.get() == previous {
            if let Some(hit) = blocker {
                item.y.set(row_past(previous, hit).max(previous));
            }
        }
        self.move_toward_origin(item, Axis::Horizontal);
    }

    /// The last row the item can go to before it pushes a later one.
    fn push_row(&self, item: &LayoutItem) -> f64 {
        let y = item.y.get();
        let left = item.x.get() + 1.0;
        let right = left + item.w.get();
        let mut stop = f64::INFINITY;
        let mut barrier = f64::NEG_INFINITY;
        for other in self.sorted[self.index_of(item) + 1..]
            .iter()
            .filter(|other| !other.is_static)
        {
            let from = other.y.get().max(barrier) - item.h.get();
            if !self.has_statics {
                barrier = barrier.max(other.y.get());
            }
            let is_in_way = other.i != item.i && other.x.get() < right && other.right() > left;
            if is_in_way && other.bottom() > from.max(y) {
                stop = stop.min(from);
            }
        }
        if stop == f64::INFINITY {
            stop
        } else if stop > y {
            advance_rows(y, ((stop - y).floor() - 1.0).max(0.0))
        } else {
            y
        }
    }
}

/// How many of the steps towards 0 the item can go before it hits `other`.
fn reach_steps(item: &LayoutItem, other: &LayoutItem, along: Axis, start: f64, steps: f64) -> f64 {
    let across = along.across();
    let passes_by = other.i == item.i
        || across.end(item) <= across.pos(other)
        || across.pos(item) >= across.end(other);
    if passes_by {
        return steps;
    }
    let distance = ((start - along.end(other)).floor() + 1.0).max(1.0);
    let position = start - distance;
    let misses = distance >= steps
        || position + along.size(item) <= along.pos(other)
        || position >= along.end(other);
    if misses {
        steps
    } else {
        distance
    }
}

fn row_past(y: f64, blocker: &LayoutItem) -> f64 {
    let end = blocker.bottom();
    let mut steps = (end - y).ceil().max(1.0);
    while steps > 1.0 && steps - 1.0 < steps && advance_rows(y, steps - 1.0) >= end {
        steps -= 1.0;
    }
    let next = advance_rows(y, steps);
    if next > y {
        next
    } else {
        end
    }
}

fn compact_along(axis: Axis, input: &[Item], cols: f64) -> Layout {
    let layout = normalize(input, true);
    let fixed = statics(&layout);
    let mut max_y = match axis {
        Axis::Vertical => bottom(&fixed),
        Axis::Horizontal => 0.0,
    };
    let mut sorted = layout.to_vec();
    sorted.sort_by(|a, b| axis.compare(a, b));
    let mut original_indices = HashMap::new();
    for (index, item) in layout.iter().enumerate() {
        original_indices.entry(Rc::as_ptr(item)).or_insert(index);
    }
    let mut pass = CompactionPass::new(axis, cols, fixed, &sorted);
    let mut out = layout.to_vec();
    for original in &sorted {
        let item = Rc::new(LayoutItem::clone(original));
        if !item.is_static {
            pass.place(&item, max_y);
            max_y = max_y.max(item.bottom());
        }
        item.moved.set(false);
        out[original_indices[&Rc::as_ptr(original)]] = item;
    }
    Shared::new(out)
}

fn compact_vertical(layout: &[Item], cols: f64) -> Layout {
    compact_along(Axis::Vertical, layout, cols)
}

fn compact_horizontal(layout: &[Item], cols: f64) -> Layout {
    compact_along(Axis::Horizontal, layout, cols)
}

fn keep_places(layout: &[Item], _cols: f64) -> Layout {
    Shared::new(clone_layout(&normalize(layout, true)))
}

impl Compactor {
    pub fn new(kind: CompactType, allow_overlap: bool, prevent_collision: bool) -> Self {
        let compact = match kind {
            CompactType::Vertical if !allow_overlap => compact_vertical,
            CompactType::Horizontal if !allow_overlap => compact_horizontal,
            _ => keep_places,
        };
        Self {
            kind,
            allow_overlap,
            prevent_collision,
            compact,
        }
    }
}

impl Default for Compactor {
    fn default() -> Self {
        Self::new(CompactType::Vertical, false, false)
    }
}
