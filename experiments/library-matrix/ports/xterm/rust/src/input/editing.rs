//! Erasing, inserting, deleting and scrolling of cells and lines.

use super::handler::InputHandler;
use crate::buffer::attributes::{bg, Attributes, Cell};
use crate::buffer::line::BufferLine;
use crate::parser::params::Params;

impl InputHandler {
    fn erase_in_line_at(
        &mut self,
        y: i32,
        start: i32,
        end: i32,
        clear_wrap: bool,
        respect_protect: bool,
    ) {
        let erase = self.erase_cell();
        let line = self.buffer_mut().line_mut(y);
        line.replace_cells(start as usize, end as usize, &erase, respect_protect);
        if clear_wrap {
            line.is_wrapped = false;
        }
    }

    fn reset_line(&mut self, y: i32, respect_protect: bool) {
        let erase = self.erase_cell();
        let buffer = self.buffer_mut();
        let row = buffer.row(y);
        if let Some(line) = buffer.lines.get_mut(row) {
            line.fill(&erase, respect_protect);
            line.is_wrapped = false;
            buffer.lines.observer.clear_line(row as i32);
        }
    }

    pub fn erase_in_display(&mut self, params: &Params, respect_protect: bool) -> bool {
        let (cols, rows) = (self.service.cols, self.service.rows);
        self.restrict_cursor_to(cols);
        let (x, y) = (self.buffer().x, self.buffer().y);
        match params.get(0) {
            0 => {
                self.dirty.mark(y);
                self.erase_in_line_at(y, x, cols, x == 0, respect_protect);
                for y in y + 1..rows {
                    self.reset_line(y, respect_protect);
                }
                self.dirty.mark(rows);
            }
            1 => {
                self.dirty.mark(y);
                self.erase_in_line_at(y, 0, x + 1, true, respect_protect);
                if x + 1 >= cols {
                    // The original leaves out the scrollback here and changes line `y + 1` of it.
                    if let Some(line) = self.buffer_mut().lines.get_mut(y as usize + 1) {
                        line.is_wrapped = false;
                    }
                }
                for y in (0..y).rev() {
                    self.reset_line(y, respect_protect);
                }
                self.dirty.mark(0);
            }
            2 => {
                self.dirty.mark(rows - 1);
                for y in (0..rows).rev() {
                    self.reset_line(y, respect_protect);
                }
                self.dirty.mark(0);
            }
            3 => {
                let buffer = self.buffer_mut();
                let scrollback = buffer.lines.len() as i32 - rows;
                if scrollback > 0 {
                    buffer.lines.trim_start(scrollback as usize);
                    buffer.ybase = (buffer.ybase - scrollback).max(0);
                    buffer.ydisp = (buffer.ydisp - scrollback).max(0);
                }
            }
            _ => {}
        }
        true
    }

    pub fn erase_in_line(&mut self, params: &Params, respect_protect: bool) -> bool {
        let cols = self.service.cols;
        self.restrict_cursor_to(cols);
        let (x, y) = (self.buffer().x, self.buffer().y);
        match params.get(0) {
            0 => self.erase_in_line_at(y, x, cols, x == 0, respect_protect),
            1 => self.erase_in_line_at(y, 0, x + 1, false, respect_protect),
            2 => self.erase_in_line_at(y, 0, cols, true, respect_protect),
            _ => {}
        }
        self.mark_cursor_row();
        true
    }

    /// Changes the cursor's line, starting at the cursor.
    fn edit_line(&mut self, edit: impl FnOnce(&mut BufferLine, usize, &Cell)) -> bool {
        self.restrict_cursor();
        let erase = self.erase_cell();
        let (x, line) = self.buffer_mut().cursor_line();
        edit(line, *x as usize, &erase);
        self.mark_cursor_row();
        true
    }

    pub fn insert_chars(&mut self, params: &Params) -> bool {
        let count = params.count() as usize;
        self.edit_line(|line, x, erase| line.insert_cells(x, count, erase))
    }

    pub fn delete_chars(&mut self, params: &Params) -> bool {
        let count = params.count() as usize;
        self.edit_line(|line, x, erase| line.delete_cells(x, count, erase))
    }

    pub fn erase_chars(&mut self, params: &Params) -> bool {
        let count = params.count() as usize;
        self.edit_line(|line, x, erase| line.replace_cells(x, x + count, erase, false))
    }

    fn is_outside_scroll_region(&self) -> bool {
        let buffer = self.buffer();
        buffer.y > buffer.scroll_bottom || buffer.y < buffer.scroll_top
    }

    /// Repeatedly takes one line out and puts a blank one in elsewhere.
    fn rotate_lines(&mut self, count: i32, from: i32, to: i32, attributes: &Attributes) {
        let buffer = self.buffer_mut();
        let (from, to) = (buffer.row(from), buffer.row(to));
        for _ in 0..count {
            buffer.lines.remove(from, 1);
            buffer
                .lines
                .insert(to, buffer.blank_line(attributes, false));
        }
    }

    pub fn insert_lines(&mut self, params: &Params) -> bool {
        self.restrict_cursor();
        if self.is_outside_scroll_region() {
            return true;
        }
        let (y, bottom) = (self.buffer().y, self.buffer().scroll_bottom);
        self.rotate_lines(params.count(), bottom, y, &self.erase_attributes());
        self.dirty.mark_range(y, bottom);
        self.buffer_mut().x = 0;
        true
    }

    pub fn delete_lines(&mut self, params: &Params) -> bool {
        self.restrict_cursor();
        if self.is_outside_scroll_region() {
            return true;
        }
        let (y, bottom) = (self.buffer().y, self.buffer().scroll_bottom);
        self.rotate_lines(params.count(), y, bottom, &self.erase_attributes());
        self.dirty.mark_range(y, bottom);
        self.buffer_mut().x = 0;
        true
    }

    pub fn scroll_up(&mut self, params: &Params) -> bool {
        let (top, bottom) = (self.buffer().scroll_top, self.buffer().scroll_bottom);
        self.rotate_lines(params.count(), top, bottom, &self.erase_attributes());
        self.mark_scroll_region();
        true
    }

    pub fn scroll_down(&mut self, params: &Params) -> bool {
        let (top, bottom) = (self.buffer().scroll_top, self.buffer().scroll_bottom);
        self.rotate_lines(params.count(), bottom, top, &Attributes::default());
        self.mark_scroll_region();
        true
    }

    /// Changes every line of the scroll region if the cursor is inside of it.
    fn edit_region(&mut self, edit: impl Fn(&mut BufferLine, &Cell)) -> bool {
        if self.is_outside_scroll_region() {
            return true;
        }
        let erase = self.erase_cell();
        let buffer = self.buffer_mut();
        for y in buffer.scroll_top..=buffer.scroll_bottom {
            let line = buffer.line_mut(y);
            edit(line, &erase);
            line.is_wrapped = false;
        }
        self.mark_scroll_region();
        true
    }

    pub fn scroll_left(&mut self, params: &Params) -> bool {
        let count = params.count() as usize;
        self.edit_region(|line, erase| line.delete_cells(0, count, erase))
    }

    pub fn scroll_right(&mut self, params: &Params) -> bool {
        let count = params.count() as usize;
        self.edit_region(|line, erase| line.insert_cells(0, count, erase))
    }

    pub fn insert_columns(&mut self, params: &Params) -> bool {
        let (x, count) = (self.buffer().x as usize, params.count() as usize);
        self.edit_region(|line, erase| line.insert_cells(x, count, erase))
    }

    pub fn delete_columns(&mut self, params: &Params) -> bool {
        let (x, count) = (self.buffer().x as usize, params.count() as usize);
        self.edit_region(|line, erase| line.delete_cells(x, count, erase))
    }

    /// DECSCA.
    pub fn select_protected(&mut self, params: &Params) -> bool {
        match params.get(0) {
            1 => self.attributes.bg |= bg::PROTECTED,
            0 | 2 => self.attributes.bg &= !bg::PROTECTED,
            _ => {}
        }
        true
    }

    /// DECALN: fills the screen with E.
    pub fn screen_alignment_pattern(&mut self) {
        let attributes = Attributes {
            fg: self.attributes.fg,
            bg: self.attributes.bg,
            ..Attributes::default()
        };
        let cell = Cell::of('E', attributes);
        self.set_cursor(0, 0);
        for offset in 0..self.service.rows {
            let buffer = self.buffer_mut();
            let row = buffer.row(buffer.y + offset);
            if let Some(line) = buffer.lines.get_mut(row) {
                line.fill(&cell, false);
                line.is_wrapped = false;
            }
        }
        self.dirty.mark_range(0, self.service.rows - 1);
        self.set_cursor(0, 0);
    }
}
