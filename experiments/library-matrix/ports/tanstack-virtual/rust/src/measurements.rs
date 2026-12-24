use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::memo::ById;
use crate::options::{KeyExtractor, LaneAssignmentMode, Options, Range, VirtualItem};

#[derive(Clone)]
pub struct MeasurementOptions {
    pub count: usize,
    pub padding_start: f64,
    pub scroll_margin: f64,
    pub get_item_key: KeyExtractor,
    pub enabled: bool,
    pub lanes: usize,
    pub lane_assignment_mode: LaneAssignmentMode,
    pub gap: f64,
}

impl PartialEq for MeasurementOptions {
    fn eq(&self, other: &Self) -> bool {
        self.count == other.count
            && self.padding_start == other.padding_start
            && self.scroll_margin == other.scroll_margin
            && std::ptr::fn_addr_eq(self.get_item_key, other.get_item_key)
            && self.enabled == other.enabled
            && self.lanes == other.lanes
            && self.lane_assignment_mode == other.lane_assignment_mode
            && self.gap == other.gap
    }
}

pub struct Resize {
    pub index: usize,
    #[expect(
        dead_code,
        reason = "upstream records it for the scroll compensation, outside this port"
    )]
    pub delta: f64,
    #[expect(dead_code, reason = "upstream records it for lists with several lanes")]
    pub lane: usize,
}

/// Every build makes a new value, whose address is what the memos compare. It takes the buffers of
/// the previous one, which nobody reads any more.
#[derive(Default)]
pub struct Measurements {
    pub len: usize,
    /// Start and size of every row.
    flat: RefCell<Vec<f64>>,
    keys: RefCell<Vec<usize>>,
    /// The items that were read.
    items: RefCell<Vec<Option<Rc<VirtualItem>>>>,
    /// The indices of the rows with an item.
    built: RefCell<Vec<usize>>,
}

pub type Sizes = HashMap<usize, f64>;

impl Measurements {
    /// Reads the item of a row and builds it on the first read.
    pub fn item_at(&self, index: usize) -> Rc<VirtualItem> {
        let slot = &mut self.items.borrow_mut()[index];
        if let Some(item) = slot {
            return Rc::clone(item);
        }
        let (start, size) = self.row(index);
        let key = self.key_at(index);
        let item = Rc::new(VirtualItem {
            index,
            key,
            start,
            size,
            end: start + size,
            lane: 0,
        });
        *slot = Some(Rc::clone(&item));
        self.built.borrow_mut().push(index);
        item
    }

    pub fn key_at(&self, index: usize) -> usize {
        self.keys.borrow()[index]
    }

    /// Start and size of a row.
    pub fn row(&self, index: usize) -> (f64, f64) {
        let flat = self.flat.borrow();
        (flat[index * 2], flat[index * 2 + 1])
    }

    /// The end of the last row; none without rows.
    pub fn end(&self) -> Option<f64> {
        let (start, size) = self.row(self.len.checked_sub(1)?);
        Some(start + size)
    }

    /// Only sizes changed: every later row moves by the resizes before it.
    pub fn shifted(&self, resizes: &[Resize], sizes: &Sizes, options: &Options) -> Self {
        let mut flat = self.flat.take();
        let keys = self.keys.take();
        let mut items = self.items.take();
        let mut built = self.built.take();
        let mut indices: Vec<usize> = resizes.iter().map(|resize| resize.index).collect();
        indices.sort_unstable();
        indices.dedup();
        let mut deltas = Vec::with_capacity(indices.len());
        for &index in &indices {
            let size = size_of(sizes, options, index, keys[index]);
            deltas.push(size - flat[index * 2 + 1]);
            flat[index * 2 + 1] = size;
        }
        let mut shift = 0.0;
        for (k, &index) in indices.iter().enumerate() {
            shift += deltas[k];
            if shift == 0.0 {
                continue;
            }
            let end = indices.get(k + 1).map_or(self.len, |next| next + 1);
            for i in index + 1..end {
                flat[i * 2] += shift;
            }
        }
        let first = indices[0];
        built.retain(|&index| {
            let keep = index < first;
            if !keep {
                items[index] = None;
            }
            keep
        });
        Self {
            len: self.len,
            flat: RefCell::new(flat),
            keys: RefCell::new(keys),
            items: RefCell::new(items),
            built: RefCell::new(built),
        }
    }

    /// Lays out the rows from `min` on.
    pub fn rebuilt(
        &self,
        measured: &MeasurementOptions,
        min: usize,
        sizes: &Sizes,
        options: &Options,
    ) -> Self {
        let MeasurementOptions {
            count,
            gap,
            get_item_key,
            ..
        } = *measured;
        let mut flat = self.flat.take();
        if flat.len() < count * 2 {
            let mut next = vec![0.0; count * 2];
            next[..min * 2].copy_from_slice(&flat[..min * 2]);
            flat = next;
        }
        let mut keys = vec![0; count];
        let mut items = vec![None; count];
        let mut built = Vec::new();
        let mut running_start = measured.padding_start + measured.scroll_margin;
        if min > 0 {
            keys[..min].copy_from_slice(&self.keys.borrow()[..min]);
            items[..min].clone_from_slice(&self.items.borrow()[..min]);
            built.extend(
                self.built
                    .borrow()
                    .iter()
                    .copied()
                    .filter(|&index| index < min),
            );
            running_start = flat[(min - 1) * 2] + flat[(min - 1) * 2 + 1] + gap;
        }
        for i in min..count {
            let key = get_item_key(i);
            keys[i] = key;
            let size = size_of(sizes, options, i, key);
            flat[i * 2] = running_start;
            flat[i * 2 + 1] = size;
            running_start += size + gap;
        }
        Self {
            len: count,
            flat: RefCell::new(flat),
            keys: RefCell::new(keys),
            items: RefCell::new(items),
            built: RefCell::new(built),
        }
    }

    /// The rows between `scroll_offset` and the end of the viewport.
    pub fn find_range(&self, outer_size: f64, scroll_offset: f64, lanes: usize) -> Range {
        let last_index = self.len - 1;
        if self.len <= lanes {
            return Range {
                start_index: 0,
                end_index: last_index,
            };
        }
        let flat = self.flat.borrow();
        let start_index = find_nearest_binary_search(&flat, self.len, scroll_offset);
        let mut end_index = start_index;
        let limit = scroll_offset + outer_size;
        while end_index < last_index && flat[end_index * 2] + flat[end_index * 2 + 1] < limit {
            end_index += 1;
        }
        Range {
            start_index,
            end_index,
        }
    }
}

fn size_of(sizes: &Sizes, options: &Options, index: usize, key: usize) -> f64 {
    sizes
        .get(&key)
        .copied()
        .unwrap_or_else(|| (options.estimate_size)(index))
}

/// The last row that starts at or before `value`. `high` is exclusive.
fn find_nearest_binary_search(flat: &[f64], mut high: usize, value: f64) -> usize {
    let mut low = 0;
    while low < high {
        let middle = (low + high - 1) / 2;
        let current = flat[middle * 2];
        if current < value {
            low = middle + 1;
        } else if current > value {
            high = middle;
        } else {
            return middle;
        }
    }
    low.saturating_sub(1)
}

#[derive(PartialEq)]
pub struct MeasurementDeps {
    pub options: ById<MeasurementOptions>,
    pub version: usize,
}

#[derive(PartialEq)]
pub struct RangeDeps {
    pub measurements: ById<Measurements>,
    pub outer_size: f64,
    pub scroll_offset: f64,
    pub lanes: usize,
    pub list_end: f64,
    pub trailing: f64,
}

#[derive(PartialEq)]
pub struct NotifyDeps {
    pub is_scrolling: bool,
    pub range: Option<Range>,
}

pub struct IndexDeps {
    pub range_extractor: crate::options::RangeExtractor,
    pub overscan: usize,
    pub count: usize,
    pub range: Option<Range>,
    pub lanes: usize,
}

impl PartialEq for IndexDeps {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.range_extractor, other.range_extractor)
            && self.overscan == other.overscan
            && self.count == other.count
            && self.range == other.range
            && self.lanes == other.lanes
    }
}

#[derive(PartialEq)]
pub struct ItemDeps {
    pub indexes: ById<Vec<usize>>,
    pub measurements: ById<Measurements>,
    pub hold: f64,
}
