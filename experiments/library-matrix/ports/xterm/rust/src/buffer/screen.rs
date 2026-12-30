//! One screen with its scrollback, and the pair of screens a terminal switches between.

use super::attributes::{Attributes, Cell};
use super::circular_list::CircularList;
use super::line::BufferLine;
use super::links::{Markers, SharedLinks};
use super::reflow::{insert_lines, remove_lines, unwrap_lines, wrap_group, Insertion, Lines};
use crate::input::charsets::Charset;

const TAB_STOP_WIDTH: usize = 8;

#[derive(Clone, Copy)]
pub struct Options {
    pub scrollback: usize,
    pub reflow_cursor_line: bool,
}

/// What DECSC saves.
#[derive(Default)]
pub struct SavedCursor {
    pub x: i32,
    pub y: i32,
    pub fg: u32,
    pub bg: u32,
    pub charset: Option<Charset>,
}

pub struct Buffer {
    pub lines: Lines,
    /// First row of the viewport and first row of the screen, as indexes into `lines`.
    pub ydisp: i32,
    pub ybase: i32,
    /// Cursor, relative to the screen. `x` is one past the last column before a wrap.
    pub x: i32,
    pub y: i32,
    pub scroll_top: i32,
    pub scroll_bottom: i32,
    pub tabs: Vec<bool>,
    pub saved: SavedCursor,
    has_scrollback: bool,
    options: Options,
    links: SharedLinks,
    cols: i32,
    rows: i32,
}

impl Buffer {
    fn new(
        has_scrollback: bool,
        options: Options,
        links: SharedLinks,
        cols: i32,
        rows: i32,
    ) -> Self {
        let length = correct_length(has_scrollback, options, rows);
        let mut buffer = Self {
            lines: CircularList::new(length, Markers::new(links.clone())),
            ydisp: 0,
            ybase: 0,
            x: 0,
            y: 0,
            scroll_top: 0,
            scroll_bottom: rows - 1,
            tabs: Vec::new(),
            saved: SavedCursor::default(),
            has_scrollback,
            options,
            links,
            cols,
            rows,
        };
        buffer.reset_tab_stops();
        buffer
    }

    /// A row of the screen.
    pub fn row(&self, y: i32) -> usize {
        (self.ybase + y) as usize
    }

    pub fn line_mut(&mut self, y: i32) -> &mut BufferLine {
        let row = self.row(y);
        self.lines
            .get_mut(row)
            .expect("a line for every row of the screen")
    }

    /// The cursor's column and line.
    pub fn cursor_line(&mut self) -> (&mut i32, &mut BufferLine) {
        let row = self.row(self.y);
        let line = self
            .lines
            .get_mut(row)
            .expect("a line for every row of the screen");
        (&mut self.x, line)
    }

    /// Copies cells between two rows, which may be the same.
    pub fn copy_cells(
        &mut self,
        (from, from_col): (usize, usize),
        (to, to_col): (usize, usize),
        count: usize,
    ) {
        if from == to {
            if let Some(line) = self.lines.get_mut(to) {
                line.copy_cells_within(from_col, to_col, count, false);
            }
        } else if let Some(source) = self.lines.take(from) {
            if let Some(line) = self.lines.get_mut(to) {
                line.copy_cells_from(&source, from_col, to_col, count, false);
            }
            self.lines.set(from, Some(source));
        }
    }

    pub fn blank_line(&self, attributes: &Attributes, is_wrapped: bool) -> BufferLine {
        BufferLine::new(self.cols as usize, &Cell::null(*attributes), is_wrapped)
    }

    fn fill_viewport_rows(&mut self, attributes: &Attributes) {
        if self.lines.len() == 0 {
            for _ in 0..self.rows {
                self.lines.push(self.blank_line(attributes, false));
            }
        }
    }

    fn clear(&mut self) {
        self.ydisp = 0;
        self.ybase = 0;
        self.x = 0;
        self.y = 0;
        let length = correct_length(self.has_scrollback, self.options, self.rows);
        self.lines = CircularList::new(length, Markers::new(self.links.clone()));
        self.scroll_top = 0;
        self.scroll_bottom = self.rows - 1;
        self.reset_tab_stops();
    }

    fn resize(&mut self, new_cols: i32, new_rows: i32) {
        let null = Cell::null(Attributes::default());
        let new_max_length = correct_length(self.has_scrollback, self.options, new_rows);
        if new_max_length > self.lines.max_length() {
            self.lines.set_max_length(new_max_length);
        }

        if self.lines.len() > 0 {
            if self.cols < new_cols {
                self.resize_lines(new_cols, &null);
            }

            let mut add_to_y = 0;
            for _ in self.rows..new_rows {
                if self.lines.len() as i32 >= new_rows + self.ybase {
                    continue;
                }
                if self.ybase > 0 && self.lines.len() as i32 <= self.ybase + self.y + add_to_y + 1 {
                    // There is scrollback and nothing below the cursor: scroll up.
                    self.ybase -= 1;
                    add_to_y += 1;
                    self.ydisp = (self.ydisp - 1).max(0);
                } else {
                    self.lines
                        .push(BufferLine::new(new_cols as usize, &null, false));
                }
            }
            for _ in new_rows..self.rows {
                if self.lines.len() as i32 <= new_rows + self.ybase {
                    continue;
                }
                if self.lines.len() as i32 > self.ybase + self.y + 1 {
                    // A line below the cursor.
                    self.lines.pop();
                } else {
                    self.ybase += 1;
                    self.ydisp += 1;
                }
            }

            if new_max_length < self.lines.max_length() {
                let excess = self.lines.len().saturating_sub(new_max_length);
                if excess > 0 {
                    self.lines.trim_start(excess);
                    self.ybase = (self.ybase - excess as i32).max(0);
                    self.ydisp = (self.ydisp - excess as i32).max(0);
                    self.saved.y = (self.saved.y - excess as i32).max(0);
                }
                self.lines.set_max_length(new_max_length);
            }

            self.x = self.x.min(new_cols - 1);
            self.y = self.y.min(new_rows - 1) + add_to_y;
            self.saved.x = self.saved.x.min(new_cols - 1);
            self.scroll_top = 0;
        }
        self.scroll_bottom = new_rows - 1;

        if self.has_scrollback {
            if new_cols > self.cols {
                self.reflow_larger(new_cols, new_rows, &null);
            } else if new_cols < self.cols {
                self.reflow_smaller(new_cols, new_rows, &null);
                self.resize_lines(new_cols, &null);
            }
        }
        self.cols = new_cols;
        self.rows = new_rows;
    }

    fn resize_lines(&mut self, cols: i32, null: &Cell) {
        for index in 0..self.lines.len() {
            if let Some(line) = self.lines.get_mut(index) {
                line.resize(cols as usize, null);
            }
        }
    }

    fn reflow_larger(&mut self, new_cols: i32, new_rows: i32, null: &Cell) {
        let cursor = self.row(self.y);
        let removals = unwrap_lines(
            &mut self.lines,
            self.cols as usize,
            new_cols as usize,
            cursor,
            null,
            self.options.reflow_cursor_line,
        );
        if removals.is_empty() {
            return;
        }
        let removed = remove_lines(&mut self.lines, &removals) as i32;
        for _ in 0..removed {
            if self.ybase == 0 {
                self.y = (self.y - 1).max(0);
                if (self.lines.len() as i32) < new_rows {
                    self.lines
                        .push(BufferLine::new(new_cols as usize, null, false));
                }
            } else {
                if self.ydisp == self.ybase {
                    self.ydisp -= 1;
                }
                self.ybase -= 1;
            }
        }
        self.saved.y = (self.saved.y - removed).max(0);
    }

    fn reflow_smaller(&mut self, new_cols: i32, new_rows: i32, null: &Cell) {
        let mut insertions = Vec::new();
        let mut inserted = 0;
        // Backwards, because lines at the start may be trimmed.
        let mut next = self.lines.len();
        while next > 0 {
            let end = next;
            next -= 1;
            let fits =
                |line: &BufferLine| !line.is_wrapped && line.trimmed_length() <= new_cols as usize;
            if self.lines.get(next).is_none_or(fits) {
                continue;
            }
            while next > 0 && self.lines.get(next).is_some_and(|line| line.is_wrapped) {
                next -= 1;
            }
            let start = next;
            if !self.options.reflow_cursor_line && (start..end).contains(&self.row(self.y)) {
                continue;
            }

            let count = end - start;
            let added = wrap_group(
                &mut self.lines,
                start,
                count,
                self.cols as usize,
                new_cols as usize,
                null,
            );
            let lines_to_add = added.as_ref().map_or(-1, |lines| lines.len() as i32);
            let length = self.lines.len() as i32;
            let max_length = self.lines.max_length() as i32;
            let filled = if self.ybase == 0 && self.y != length - 1 {
                self.y
            } else {
                length
            };
            let trimmed = (filled - max_length + lines_to_add).max(0);
            if let Some(lines) = added.filter(|lines| !lines.is_empty()) {
                let amount = lines.len();
                insertions.push(Insertion {
                    start: end + inserted,
                    lines,
                });
                inserted += amount;
            }

            for _ in 0..lines_to_add - trimmed {
                if self.ybase == 0 {
                    if self.y < new_rows - 1 {
                        self.y += 1;
                        self.lines.pop();
                    } else {
                        self.ybase += 1;
                        self.ydisp += 1;
                    }
                } else if self.ybase
                    < max_length.min(self.lines.len() as i32 + inserted as i32) - new_rows
                {
                    if self.ybase == self.ydisp {
                        self.ydisp += 1;
                    }
                    self.ybase += 1;
                }
            }
            self.saved.y = (self.saved.y + lines_to_add).min(self.ybase + new_rows - 1);
        }
        if !insertions.is_empty() {
            insert_lines(&mut self.lines, insertions, inserted);
        }
    }

    fn has_tab_stop(&self, x: i32) -> bool {
        usize::try_from(x).is_ok_and(|x| self.tabs.get(x).copied().unwrap_or(false))
    }

    pub fn set_tab_stop(&mut self, x: usize) {
        if x >= self.tabs.len() {
            self.tabs.resize(x + 1, false);
        }
        self.tabs[x] = true;
    }

    fn reset_tab_stops(&mut self) {
        self.tabs.clear();
        self.add_tab_stops(0);
    }

    fn add_tab_stops(&mut self, from: i32) {
        for x in (from..self.cols).step_by(TAB_STOP_WIDTH) {
            self.set_tab_stop(x as usize);
        }
    }

    /// Continues the tab stops after a resize from the last one before `x`.
    fn extend_tab_stops(&mut self, x: i32) {
        let from = if self.has_tab_stop(x) {
            x
        } else {
            self.previous_stop(x)
        };
        self.add_tab_stops(from);
    }

    pub fn previous_stop(&self, x: i32) -> i32 {
        let mut x = x - 1;
        while !self.has_tab_stop(x) && x > 0 {
            x -= 1;
        }
        self.clamp_col(x)
    }

    pub fn next_stop(&self, x: i32) -> i32 {
        let mut x = x + 1;
        while !self.has_tab_stop(x) && x < self.cols {
            x += 1;
        }
        self.clamp_col(x)
    }

    fn clamp_col(&self, x: i32) -> i32 {
        if x >= self.cols {
            self.cols - 1
        } else {
            x.max(0)
        }
    }
}

fn correct_length(has_scrollback: bool, options: Options, rows: i32) -> usize {
    rows as usize
        + if has_scrollback {
            options.scrollback
        } else {
            0
        }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Normal,
    Alternate,
}

/// The normal screen with scrollback and the alternate screen without.
pub struct BufferSet {
    pub normal: Buffer,
    pub alternate: Buffer,
    pub active: Screen,
}

impl BufferSet {
    pub fn new(options: Options, links: &SharedLinks, cols: i32, rows: i32) -> Self {
        let mut normal = Buffer::new(true, options, links.clone(), cols, rows);
        normal.fill_viewport_rows(&Attributes::default());
        let alternate = Buffer::new(false, options, links.clone(), cols, rows);
        Self {
            normal,
            alternate,
            active: Screen::Normal,
        }
    }

    pub fn active(&self) -> &Buffer {
        match self.active {
            Screen::Normal => &self.normal,
            Screen::Alternate => &self.alternate,
        }
    }

    pub fn active_mut(&mut self) -> &mut Buffer {
        match self.active {
            Screen::Normal => &mut self.normal,
            Screen::Alternate => &mut self.alternate,
        }
    }

    /// Returns whether the screen changed.
    pub fn activate_normal(&mut self) -> bool {
        if self.active == Screen::Normal {
            return false;
        }
        self.normal.x = self.alternate.x;
        self.normal.y = self.alternate.y;
        self.alternate.lines.observer.clear();
        self.alternate.clear();
        self.active = Screen::Normal;
        true
    }

    pub fn activate_alternate(&mut self, fill: &Attributes) -> bool {
        if self.active == Screen::Alternate {
            return false;
        }
        self.alternate.fill_viewport_rows(fill);
        self.alternate.x = self.normal.x;
        self.alternate.y = self.normal.y;
        self.active = Screen::Alternate;
        true
    }

    pub fn resize(&mut self, cols: i32, rows: i32) {
        self.normal.resize(cols, rows);
        self.alternate.resize(cols, rows);
        self.normal.extend_tab_stops(cols);
        self.alternate.extend_tab_stops(cols);
    }
}
