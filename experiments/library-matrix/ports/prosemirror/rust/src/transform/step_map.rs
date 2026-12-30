use std::fmt;
use std::rc::Rc;

/// Where a position inside a replaced range was: enough to find it again in the inverse of the map.
#[derive(Debug, Clone, Copy)]
pub struct Recovery {
    range: usize,
    offset: usize,
}

/// What a map deleted around a position, as a set of flags.
#[derive(Debug, Clone, Copy, Default)]
pub struct Deletion(u8);

impl Deletion {
    const BEFORE: u8 = 1;
    const AFTER: u8 = 2;
    const ACROSS: u8 = 4;
    const SIDE: u8 = 8;

    pub fn union(self, other: Deletion) -> Deletion {
        Deletion(self.0 | other.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MapResult {
    pub pos: usize,
    pub deletion: Deletion,
    pub recover: Option<Recovery>,
}

impl MapResult {
    /// Whether the content on the side that the position was associated with was deleted.
    pub fn deleted(&self) -> bool {
        self.deletion.0 & Deletion::SIDE > 0
    }

    pub fn deleted_before(&self) -> bool {
        self.deletion.0 & (Deletion::BEFORE | Deletion::ACROSS) > 0
    }

    pub fn deleted_after(&self) -> bool {
        self.deletion.0 & (Deletion::AFTER | Deletion::ACROSS) > 0
    }

    pub fn deleted_across(&self) -> bool {
        self.deletion.0 & Deletion::ACROSS > 0
    }
}

/// A replaced range, by its start and its sizes before and after.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    pub start: usize,
    pub old_size: usize,
    pub new_size: usize,
}

/// A replaced range in the documents before and after a map.
pub struct MappedRange {
    pub old_start: usize,
    pub old_end: usize,
    pub new_start: usize,
    pub new_end: usize,
}

/// The ranges that a step replaced. An inverted map shares them, and swaps their sizes.
#[derive(Clone, Default)]
pub struct StepMap {
    ranges: Rc<[Range]>,
    inverted: bool,
}

fn shift(pos: usize, diff: isize) -> usize {
    pos.wrapping_add_signed(diff)
}

/// A changed range that contains or touches a position.
struct Hit {
    index: usize,
    start: usize,
    end: usize,
    mapped: usize,
}

impl StepMap {
    pub fn new<const N: usize>(ranges: [(usize, usize, usize); N]) -> Self {
        let range = |(start, old_size, new_size)| Range {
            start,
            old_size,
            new_size,
        };
        StepMap::from_ranges(ranges.map(range).into())
    }

    fn from_ranges(ranges: Vec<Range>) -> Self {
        StepMap {
            ranges: ranges.into(),
            inverted: false,
        }
    }

    pub fn raw_ranges(&self) -> &[Range] {
        &self.ranges
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub fn invert(&self) -> StepMap {
        StepMap {
            ranges: self.ranges.clone(),
            inverted: !self.inverted,
        }
    }

    fn sizes(&self, range: &Range) -> (usize, usize) {
        if self.inverted {
            (range.new_size, range.old_size)
        } else {
            (range.old_size, range.new_size)
        }
    }

    /// The ranges with their positions on both sides.
    pub fn ranges(&self) -> impl Iterator<Item = MappedRange> + '_ {
        let mut diff = 0;
        self.ranges.iter().map(move |range| {
            let (old_size, new_size) = self.sizes(range);
            let (old_start, new_start) = if self.inverted {
                (shift(range.start, -diff), range.start)
            } else {
                (range.start, shift(range.start, diff))
            };
            diff += new_size as isize - old_size as isize;
            MappedRange {
                old_start,
                old_end: old_start + old_size,
                new_start,
                new_end: new_start + new_size,
            }
        })
    }

    pub fn recover(&self, recovery: Recovery) -> usize {
        let mut diff = 0;
        if !self.inverted {
            for range in &self.ranges[..recovery.range] {
                diff += range.new_size as isize - range.old_size as isize;
            }
        }
        shift(self.ranges[recovery.range].start, diff) + recovery.offset
    }

    /// Maps a position. With `assoc` below zero it stays before content inserted at it.
    pub fn map(&self, pos: usize, assoc: i32) -> usize {
        match self.locate(pos, assoc) {
            Ok(hit) => hit.mapped,
            Err(mapped) => mapped,
        }
    }

    pub fn map_result(&self, pos: usize, assoc: i32) -> MapResult {
        let hit = match self.locate(pos, assoc) {
            Ok(hit) => hit,
            Err(mapped) => {
                return MapResult {
                    pos: mapped,
                    deletion: Deletion::default(),
                    recover: None,
                }
            }
        };
        let Hit { start, end, .. } = hit;
        let kept_edge = if assoc < 0 { start } else { end };
        let mut deletion = 0;
        if end > start {
            deletion = if pos == start {
                Deletion::AFTER
            } else if pos == end {
                Deletion::BEFORE
            } else {
                Deletion::ACROSS
            };
            if pos != kept_edge {
                deletion |= Deletion::SIDE;
            }
        }
        MapResult {
            pos: hit.mapped,
            deletion: Deletion(deletion),
            recover: (pos != kept_edge).then_some(Recovery {
                range: hit.index,
                offset: pos - start,
            }),
        }
    }

    /// The range that a position touches, or else the mapped position.
    fn locate(&self, pos: usize, assoc: i32) -> Result<Hit, usize> {
        let mut diff = 0;
        for (index, range) in self.ranges.iter().enumerate() {
            let start = if self.inverted {
                shift(range.start, -diff)
            } else {
                range.start
            };
            if start > pos {
                break;
            }
            let (old_size, new_size) = self.sizes(range);
            let end = start + old_size;
            if pos <= end {
                let side = if old_size == 0 {
                    assoc
                } else if pos == start {
                    -1
                } else if pos == end {
                    1
                } else {
                    assoc
                };
                let mapped = shift(start, diff) + if side < 0 { 0 } else { new_size };
                return Ok(Hit {
                    index,
                    start,
                    end,
                    mapped,
                });
            }
            diff += new_size as isize - old_size as isize;
        }
        Err(shift(pos, diff))
    }

    /// One map with the effect of this one followed by `other`.
    pub fn compose(&self, other: &StepMap) -> StepMap {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        let mut first = RangeCursor::new(self);
        let mut second = RangeCursor::new(other);
        let mut result = Vec::new();
        while !(first.done() && second.done()) {
            let (start, mut middle_end, mut deleted, mut inserted);
            if first.from_b < second.from_a {
                (start, deleted, inserted) = (first.from_a, first.deleted, first.inserted);
                middle_end = first.from_b + inserted;
                first.advance();
            } else {
                (start, deleted, inserted) = (
                    second.from_a - first.offset,
                    second.deleted,
                    second.inserted,
                );
                middle_end = second.from_a + deleted;
                second.advance();
            }
            // Take in the ranges of both maps that touch the current one in the middle document.
            loop {
                if first.from_b < second.from_a && first.from_b < middle_end {
                    let end = first.from_b + first.inserted;
                    let overlap = end.min(middle_end) - first.from_b;
                    deleted += first.deleted - overlap;
                    inserted += first.inserted - overlap;
                    middle_end = middle_end.max(end);
                    first.advance();
                } else if second.from_a < middle_end {
                    let end = second.from_a + second.deleted;
                    let overlap = end.min(middle_end) - second.from_a;
                    deleted += second.deleted - overlap;
                    inserted += second.inserted - overlap;
                    middle_end = middle_end.max(end);
                    second.advance();
                } else {
                    break;
                }
            }
            result.push(Range {
                start: start as usize,
                old_size: deleted as usize,
                new_size: inserted as usize,
            });
        }
        StepMap::from_ranges(result)
    }
}

impl fmt::Display for StepMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let numbers = self
            .ranges
            .iter()
            .map(|range| format!("{},{},{}", range.start, range.old_size, range.new_size));
        let sign = if self.inverted { "-" } else { "" };
        write!(f, "{sign}[{}]", numbers.collect::<Vec<_>>().join(","))
    }
}

/// Walks the ranges of a map with their positions in the documents before (A) and after it (B).
struct RangeCursor<'a> {
    map: &'a StepMap,
    index: usize,
    from_a: isize,
    from_b: isize,
    deleted: isize,
    inserted: isize,
    offset: isize,
}

impl<'a> RangeCursor<'a> {
    const END: isize = 1_000_000_000;

    fn new(map: &'a StepMap) -> Self {
        let mut cursor = RangeCursor {
            map,
            index: 0,
            from_a: -1,
            from_b: -1,
            deleted: 0,
            inserted: 0,
            offset: 0,
        };
        cursor.advance();
        cursor
    }

    fn done(&self) -> bool {
        self.from_a == Self::END
    }

    fn advance(&mut self) {
        self.offset += self.inserted - self.deleted;
        let Some(range) = self.map.ranges.get(self.index) else {
            (self.from_a, self.from_b) = (Self::END, Self::END);
            (self.deleted, self.inserted) = (0, 0);
            return;
        };
        let (deleted, inserted) = self.map.sizes(range);
        let start = range.start as isize;
        (self.deleted, self.inserted) = (deleted as isize, inserted as isize);
        (self.from_a, self.from_b) = if self.map.inverted {
            (start - self.offset, start)
        } else {
            (start, start + self.offset)
        };
        self.index += 1;
    }
}
