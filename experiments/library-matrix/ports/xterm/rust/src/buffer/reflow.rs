//! Rewrapping of wrapped lines when the width changes. One group is a line and the wrapped lines
//! below it.

use super::attributes::Cell;
use super::circular_list::{CircularList, Observer};
use super::line::BufferLine;
use super::links::Markers;

pub type Lines = CircularList<BufferLine, Markers>;

/// The lines of one group: `count` lines of the list from `start` on, then lines that are not in
/// the list yet.
struct Group<'a> {
    lines: &'a mut Lines,
    start: usize,
    count: usize,
    added: Vec<BufferLine>,
}

impl Group<'_> {
    fn len(&self) -> usize {
        self.count + self.added.len()
    }

    fn slot(&mut self, index: usize) -> Option<&mut BufferLine> {
        match index.checked_sub(self.count) {
            None => self.lines.get_mut(self.start + index),
            Some(added) => self.added.get_mut(added),
        }
    }

    fn get(&self, index: usize) -> &BufferLine {
        match index.checked_sub(self.count) {
            None => self
                .lines
                .get(self.start + index)
                .expect("line of a wrapped group"),
            Some(added) => &self.added[added],
        }
    }

    fn get_mut(&mut self, index: usize) -> &mut BufferLine {
        self.slot(index).expect("line of a wrapped group")
    }

    /// Copies cells between two lines, which may be the same.
    fn copy(
        &mut self,
        (from, from_col): (usize, usize),
        (to, to_col): (usize, usize),
        cells: usize,
        reverse: bool,
    ) {
        if from == to {
            self.get_mut(to)
                .copy_cells_within(from_col, to_col, cells, reverse);
            return;
        }
        let source = std::mem::take(self.get_mut(from));
        self.get_mut(to)
            .copy_cells_from(&source, from_col, to_col, cells, reverse);
        *self.get_mut(from) = source;
    }

    /// The length of a line of the group, without the empty last cell that a wide character
    /// leaves when it wraps.
    fn trimmed_length(&self, index: usize, cols: usize) -> usize {
        let line = self.get(index);
        if index == self.len() - 1 {
            return line.trimmed_length();
        }
        let ends_empty = !line.has_content(cols - 1) && line.width(cols - 1) == 1;
        if ends_empty && self.get(index + 1).width(0) == 2 {
            cols - 1
        } else {
            cols
        }
    }

    /// Where the group wraps at the new width. A line is one cell shorter if a wide character
    /// would be cut.
    fn new_lengths(&self, old_cols: usize, new_cols: usize) -> Vec<usize> {
        let mut lengths = Vec::new();
        let needed: usize = (0..self.len())
            .map(|index| self.trimmed_length(index, old_cols))
            .sum();
        let (mut col, mut line, mut available) = (0, 0, 0);
        while available < needed {
            if needed - available < new_cols {
                lengths.push(needed - available);
                break;
            }
            col += new_cols;
            let old_length = self.trimmed_length(line, old_cols);
            if col > old_length {
                col -= old_length;
                line += 1;
            }
            let ends_with_wide = self.get(line).width(col - 1) == 2;
            if ends_with_wide {
                col -= 1;
            }
            let length = if ends_with_wide {
                new_cols - 1
            } else {
                new_cols
            };
            lengths.push(length);
            available += length;
        }
        lengths
    }
}

/// A run of lines to take out of the list or to put into it.
pub struct Removal {
    start: usize,
    count: usize,
}

pub struct Insertion {
    /// Index in the list after the insertions before it.
    pub start: usize,
    pub lines: Vec<BufferLine>,
}

/// Moves cells up within every group and returns the lines that are left empty.
pub fn unwrap_lines(
    lines: &mut Lines,
    old_cols: usize,
    new_cols: usize,
    cursor: usize,
    null: &Cell,
    reflow_cursor_line: bool,
) -> Vec<Removal> {
    let mut removals = Vec::new();
    let mut y = 0;
    while y + 1 < lines.len() {
        let mut end = y + 1;
        while end < lines.len() && lines.get(end).is_some_and(|line| line.is_wrapped) {
            end += 1;
        }
        let count = end - y;
        if count == 1 || (!reflow_cursor_line && (y..end).contains(&cursor)) {
            y = end;
            continue;
        }
        let mut group = Group {
            lines,
            start: y,
            count,
            added: Vec::new(),
        };

        let (mut to, mut to_col) = (0, group.trimmed_length(0, old_cols));
        let (mut from, mut from_col) = (1, 0);
        while from < count {
            let from_length = group.trimmed_length(from, old_cols);
            let cells = (from_length - from_col).min(new_cols - to_col);
            group.copy((from, from_col), (to, to_col), cells, false);
            to_col += cells;
            if to_col == new_cols {
                to += 1;
                to_col = 0;
            }
            from_col += cells;
            if from_col == from_length {
                from += 1;
                from_col = 0;
            }
            // A wide character must not be cut at the end of the line above.
            if to_col == 0 && to != 0 && group.get(to - 1).width(new_cols - 1) == 2 {
                group.copy((to - 1, new_cols - 1), (to, 0), 1, false);
                to_col = 1;
                group.get_mut(to - 1).set_cell(new_cols - 1, null);
            }
        }
        group
            .get_mut(to)
            .replace_cells(to_col, new_cols, null, false);

        let empty = (1..count)
            .rev()
            .take_while(|&index| index > to || group.get(index).trimmed_length() == 0)
            .count();
        if empty > 0 {
            removals.push(Removal {
                start: end - empty,
                count: empty,
            });
        }
        y = end;
    }
    removals
}

/// Takes the emptied lines out in one pass and returns how many there were.
pub fn remove_lines(lines: &mut Lines, removals: &[Removal]) -> usize {
    let mut layout = Vec::new();
    let mut removed = 0;
    let mut next = removals.iter().peekable();
    let mut index = 0;
    while index < lines.len() {
        match next.next_if(|removal| removal.start == index) {
            Some(removal) => {
                lines.observer.on_delete(index - removed, removal.count);
                index += removal.count;
                removed += removal.count;
            }
            None => {
                layout.push(index);
                index += 1;
            }
        }
    }
    let kept: Vec<_> = layout.into_iter().map(|index| lines.take(index)).collect();
    let length = kept.len();
    for (index, line) in kept.into_iter().enumerate() {
        lines.set(index, line);
    }
    lines.set_len(length);
    removed
}

/// Rewraps the group `[start, start + count)` to a smaller width and returns the lines it needs in
/// addition, or `None` if it needs one less (a group whose cells are all empty).
pub fn wrap_group(
    lines: &mut Lines,
    start: usize,
    count: usize,
    old_cols: usize,
    new_cols: usize,
    null: &Cell,
) -> Option<Vec<BufferLine>> {
    let mut group = Group {
        lines,
        start,
        count,
        added: Vec::new(),
    };
    let last_length = group.get(count - 1).trimmed_length();
    let lengths = group.new_lengths(old_cols, new_cols);
    let added = lengths.len().checked_sub(count)?;
    group.added = (0..added)
        .map(|_| BufferLine::new(new_cols, null, true))
        .collect();

    // Backwards, because the cells move down within the same lines. `to` counts from 1.
    let mut to = lengths.len();
    let mut to_col = lengths[to - 1];
    let mut from = count;
    let mut from_col = last_length;
    while from > 0 && to > 0 {
        let cells = from_col.min(to_col);
        group.copy(
            (from - 1, from_col - cells),
            (to - 1, to_col - cells),
            cells,
            true,
        );
        to_col -= cells;
        if to_col == 0 {
            to -= 1;
            to_col = if to > 0 { lengths[to - 1] } else { 0 };
        }
        from_col -= cells;
        if from_col == 0 {
            from -= 1;
            // The added lines count as part of the group here.
            from_col = group.trimmed_length(from.saturating_sub(1), old_cols);
        }
    }

    // A wide character that moved to the next line leaves an empty cell.
    for (index, &length) in lengths.iter().enumerate() {
        if length < new_cols {
            group.get_mut(index).set_cell(length, null);
        }
    }
    Some(group.added)
}

/// Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
pub fn insert_lines(lines: &mut Lines, insertions: Vec<Insertion>, inserted: usize) {
    let original_length = lines.len();
    let mut originals: Vec<_> = (0..original_length)
        .map(|index| lines.take(index))
        .collect();
    let mut events = Vec::new();
    let mut pending = insertions.into_iter().peekable();
    let mut inserted_so_far = 0;
    lines.set_len(lines.max_length().min(original_length + inserted));
    let mut index = lines.len() as i32 - 1;
    while index >= 0 {
        // `originals.len()` is the number of original lines still to place.
        match pending.next_if(|next| next.start >= originals.len() + inserted_so_far) {
            Some(insertion) => {
                events.push((originals.len(), insertion.lines.len()));
                inserted_so_far += insertion.lines.len();
                for line in insertion.lines.into_iter().rev() {
                    lines.set_unchecked(index, line);
                    index -= 1;
                }
            }
            None => {
                lines.set(index as usize, originals.pop().flatten());
                index -= 1;
            }
        }
    }
    let mut emitted = 0;
    for &(index, amount) in events.iter().rev() {
        lines.observer.on_insert(index + emitted, amount);
        emitted += amount;
    }
    let overflow = (original_length + inserted).saturating_sub(lines.max_length());
    if overflow > 0 {
        lines.observer.on_trim(overflow);
    }
}
