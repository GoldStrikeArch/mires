//! core/compaction/cellIndex: the items of each column (or row), sorted by position.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use crate::collision::{is_integer, Axis};
use crate::model::{Item, LayoutItem};

const MAX_COLUMNS: f64 = 48.0;
const MIN_INDEXED_ITEMS: usize = 32;
const MAX_LANES_PER_ITEM: f64 = 32.0;
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Items by position in the lanes they cross. The index knows an item by its place in a list, which
/// the caller owns and passes to every method.
pub struct LaneIndex {
    axis: Axis,
    lanes: HashMap<usize, Vec<usize>>,
    /// The longest item added: how far before a query an overlap can start.
    longest: f64,
    stamp: u32,
    stamps: Vec<u32>,
}

impl LaneIndex {
    pub fn new(axis: Axis, capacity: usize) -> Self {
        Self {
            axis,
            lanes: HashMap::new(),
            longest: 0.0,
            stamp: 0,
            stamps: vec![0; capacity],
        }
    }

    fn units(&self, item: &LayoutItem) -> Range<usize> {
        let across = self.axis.across();
        let start = across.pos(item) as usize;
        start..start + across.size(item) as usize
    }

    fn lanes_of<'a>(&'a self, item: &LayoutItem) -> impl Iterator<Item = &'a Vec<usize>> + 'a {
        self.units(item).filter_map(|unit| self.lanes.get(&unit))
    }

    /// The first slot of the lane whose item starts at or after `from`.
    fn lower_bound(axis: Axis, items: &[Item], lane: &[usize], from: f64) -> usize {
        lane.partition_point(|&index| axis.pos(&items[index]) < from)
    }

    pub fn add(&mut self, items: &[Item], index: usize) {
        let axis = self.axis;
        let item = &items[index];
        self.longest = self.longest.max(axis.size(item));
        for unit in self.units(item) {
            let lane = self.lanes.entry(unit).or_default();
            let slot = Self::lower_bound(axis, items, lane, axis.pos(item) + 1.0);
            lane.insert(slot, index);
        }
    }

    pub fn remove(&mut self, items: &[Item], index: usize) {
        let axis = self.axis;
        let item = &items[index];
        for unit in self.units(item) {
            if let Some(lane) = self.lanes.get_mut(&unit) {
                let from = Self::lower_bound(axis, items, lane, axis.pos(item));
                if let Some(offset) = lane[from..].iter().position(|&other| other == index) {
                    lane.remove(from + offset);
                }
            }
        }
    }

    fn overlaps<'a>(
        &'a self,
        items: &'a [Item],
        query: &LayoutItem,
    ) -> impl Iterator<Item = usize> + 'a {
        let axis = self.axis;
        let from = axis.pos(query);
        let to = axis.end(query);
        self.lanes_of(query).flat_map(move |lane| {
            let start = Self::lower_bound(axis, items, lane, from - self.longest + 1.0);
            lane[start..]
                .iter()
                .copied()
                .take_while(move |&index| axis.pos(&items[index]) < to)
                .filter(move |&index| axis.end(&items[index]) > from)
        })
    }

    /// The colliding item with the lowest index.
    pub fn first_collision<'a>(&self, items: &'a [Item], query: &LayoutItem) -> Option<&'a Item> {
        self.overlaps(items, query).min().map(|index| &items[index])
    }

    /// The indices after `after` of the items that collide with `query`, in order.
    pub fn collisions_after(
        &mut self,
        items: &[Item],
        query: &LayoutItem,
        after: usize,
    ) -> Vec<usize> {
        self.stamp += 1;
        let stamp = self.stamp;
        let mut stamps = std::mem::take(&mut self.stamps);
        let mut found: Vec<usize> = self
            .overlaps(items, query)
            .filter(|&index| index > after && std::mem::replace(&mut stamps[index], stamp) != stamp)
            .collect();
        self.stamps = stamps;
        found.sort_unstable();
        found
    }

    /// Where `query`, which collides with nothing, stops on its way to 0: the first position that
    /// collides, so that the caller resolves it and pushes later items.
    pub fn stop_position(&self, items: &[Item], query: &LayoutItem) -> f64 {
        let axis = self.axis;
        let mut best = 0.0_f64;
        for lane in self.lanes_of(query) {
            let end = Self::lower_bound(axis, items, lane, axis.pos(query));
            for &index in lane[..end].iter().rev() {
                if axis.pos(&items[index]) + self.longest <= best {
                    break;
                }
                best = best.max(axis.end(&items[index]));
            }
        }
        if best > 0.0 {
            best - 1.0
        } else {
            0.0
        }
    }
}

fn is_safe_integer(value: f64) -> bool {
    is_integer(value) && value.abs() <= MAX_SAFE_INTEGER
}

/// Whether an index covers this layout: whole, unique and not too wide.
pub fn covers(layout: &[Item], cols: f64) -> bool {
    if layout.len() < MIN_INDEXED_ITEMS || !is_integer(cols) || !(1.0..=MAX_COLUMNS).contains(&cols)
    {
        return false;
    }
    let mut ids = HashSet::new();
    let mut max_bottom = 0.0_f64;
    let mut total_h = 0.0;
    layout.iter().all(|item| {
        let (x, y, w, h) = (item.x.get(), item.y.get(), item.w.get(), item.h.get());
        let is_new = ids.insert(&*item.i);
        let is_whole = [x, y, w, h].into_iter().all(is_integer);
        let fits =
            x >= 0.0 && y >= 0.0 && w >= 1.0 && h >= 1.0 && w <= cols && x + w <= MAX_COLUMNS;
        max_bottom = max_bottom.max(y + h);
        total_h += h;
        is_new
            && is_whole
            && fits
            && is_safe_integer(y + h)
            && is_safe_integer(max_bottom + 2.0 * total_h)
    })
}

pub fn is_worthwhile(layout: &[Item], axis: Axis) -> bool {
    let movable = layout.iter().filter(|item| !item.is_static).count();
    let lanes: f64 = layout.iter().map(|item| axis.across().size(item)).sum();
    lanes <= MAX_LANES_PER_ITEM * movable as f64
}
