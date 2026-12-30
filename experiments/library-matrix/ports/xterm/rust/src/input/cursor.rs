//! Cursor movement, tab stops, line feeds and what DECSC keeps.

use super::handler::InputHandler;
use crate::buffer::screen::SavedCursor;
use crate::parser::params::Params;

impl InputHandler {
    pub fn line_feed(&mut self) {
        self.mark_cursor_row();
        let (cols, rows) = (self.service.cols, self.service.rows);
        let convert_eol = self.convert_eol;
        let buffer = self.service.buffer_mut();
        if convert_eol {
            buffer.x = 0;
        }
        buffer.y += 1;
        if buffer.y == buffer.scroll_bottom + 1 {
            buffer.y -= 1;
            self.scroll(false);
        } else if buffer.y >= rows {
            buffer.y = rows - 1;
        } else {
            buffer.line_mut(buffer.y).is_wrapped = false;
        }
        let buffer = self.service.buffer_mut();
        if buffer.x >= cols {
            buffer.x -= 1;
        }
        self.mark_cursor_row();
    }

    pub fn carriage_return(&mut self) {
        self.buffer_mut().x = 0;
    }

    pub fn backspace(&mut self) {
        let cols = self.service.cols;
        if !self.modes.reverse_wraparound {
            self.restrict_cursor();
            let buffer = self.buffer_mut();
            buffer.x = (buffer.x - 1).max(0);
            return;
        }
        self.restrict_cursor_to(cols);
        let buffer = self.buffer_mut();
        if buffer.x > 0 {
            buffer.x -= 1;
        } else if buffer.y > buffer.scroll_top
            && buffer.y <= buffer.scroll_bottom
            && buffer.line_mut(buffer.y).is_wrapped
        {
            buffer.line_mut(buffer.y).is_wrapped = false;
            buffer.y -= 1;
            buffer.x = cols - 1;
            let col = buffer.x as usize;
            // A wide character that did not fit leaves an empty last cell.
            let line = buffer.line_mut(buffer.y);
            if line.has_width(col) && !line.has_content(col) {
                buffer.x -= 1;
            }
        }
        self.restrict_cursor();
    }

    pub fn tab(&mut self) {
        let cols = self.service.cols;
        let buffer = self.buffer_mut();
        if buffer.x < cols {
            buffer.x = buffer.next_stop(buffer.x);
        }
    }

    pub fn index(&mut self) {
        self.restrict_cursor();
        let rows = self.service.rows;
        let buffer = self.service.buffer_mut();
        buffer.y += 1;
        if buffer.y == buffer.scroll_bottom + 1 {
            buffer.y -= 1;
            self.scroll(false);
        } else if buffer.y >= rows {
            buffer.y = rows - 1;
        }
        self.restrict_cursor();
    }

    pub fn next_line(&mut self) {
        self.buffer_mut().x = 0;
        self.index();
    }

    pub fn reverse_index(&mut self) {
        self.restrict_cursor();
        let erase = self.erase_attributes();
        let buffer = self.service.buffer_mut();
        if buffer.y == buffer.scroll_top {
            let row = buffer.row(buffer.y);
            buffer
                .lines
                .shift_up(row, (buffer.scroll_bottom - buffer.scroll_top) as usize);
            let blank = buffer.blank_line(&erase, false);
            buffer.lines.set(row, Some(blank));
            self.mark_scroll_region();
        } else {
            buffer.y -= 1;
            self.restrict_cursor();
        }
    }

    pub fn tab_set(&mut self) {
        let buffer = self.buffer_mut();
        buffer.set_tab_stop(buffer.x as usize);
    }

    pub fn tab_clear(&mut self, params: &Params) -> bool {
        let buffer = self.buffer_mut();
        match params.get(0) {
            0 => {
                if let Some(stop) = buffer.tabs.get_mut(buffer.x as usize) {
                    *stop = false;
                }
            }
            3 => buffer.tabs.clear(),
            _ => {}
        }
        true
    }

    pub fn cursor_forward_tab(&mut self, params: &Params) -> bool {
        let cols = self.service.cols;
        let buffer = self.buffer_mut();
        if buffer.x < cols {
            for _ in 0..params.count() {
                buffer.x = buffer.next_stop(buffer.x);
            }
        }
        true
    }

    pub fn cursor_backward_tab(&mut self, params: &Params) -> bool {
        let cols = self.service.cols;
        let buffer = self.buffer_mut();
        if buffer.x < cols {
            for _ in 0..params.count() {
                buffer.x = buffer.previous_stop(buffer.x);
            }
        }
        true
    }

    pub fn cursor_up(&mut self, params: &Params) -> bool {
        let buffer = self.buffer();
        let to_top = buffer.y - buffer.scroll_top;
        let count = if to_top >= 0 {
            to_top.min(params.count())
        } else {
            params.count()
        };
        self.move_cursor(0, -count);
        true
    }

    pub fn cursor_down(&mut self, params: &Params) -> bool {
        let buffer = self.buffer();
        let to_bottom = buffer.scroll_bottom - buffer.y;
        let count = if to_bottom >= 0 {
            to_bottom.min(params.count())
        } else {
            params.count()
        };
        self.move_cursor(0, count);
        true
    }

    pub fn cursor_forward(&mut self, params: &Params) -> bool {
        self.move_cursor(params.count(), 0);
        true
    }

    pub fn cursor_backward(&mut self, params: &Params) -> bool {
        self.move_cursor(-params.count(), 0);
        true
    }

    pub fn cursor_next_line(&mut self, params: &Params) -> bool {
        self.cursor_down(params);
        self.buffer_mut().x = 0;
        true
    }

    pub fn cursor_preceding_line(&mut self, params: &Params) -> bool {
        self.cursor_up(params);
        self.buffer_mut().x = 0;
        true
    }

    pub fn cursor_char_absolute(&mut self, params: &Params) -> bool {
        self.set_cursor(params.count() - 1, self.buffer().y);
        true
    }

    pub fn cursor_position(&mut self, params: &Params) -> bool {
        let x = if params.len() >= 2 {
            params.get(1).max(1) - 1
        } else {
            0
        };
        self.set_cursor(x, params.count() - 1);
        true
    }

    pub fn line_position_absolute(&mut self, params: &Params) -> bool {
        self.set_cursor(self.buffer().x, params.count() - 1);
        true
    }

    pub fn vertical_position_relative(&mut self, params: &Params) -> bool {
        self.move_cursor(0, params.count());
        true
    }

    pub fn set_scroll_region(&mut self, params: &Params) -> bool {
        let rows = self.service.rows;
        let top = params.count();
        let bottom = match params.len() {
            0 | 1 => rows,
            _ => match params.get(1) {
                0 => rows,
                bottom => bottom.min(rows),
            },
        };
        if bottom > top {
            let buffer = self.buffer_mut();
            buffer.scroll_top = top - 1;
            buffer.scroll_bottom = bottom - 1;
            self.set_cursor(0, 0);
        }
        true
    }

    pub fn save_cursor(&mut self) {
        let (fg, bg) = (self.attributes.fg, self.attributes.bg);
        let charset = self.charsets.charset;
        let buffer = self.buffer_mut();
        buffer.saved = SavedCursor {
            x: buffer.x,
            y: buffer.ybase + buffer.y,
            fg,
            bg,
            charset,
        };
    }

    /// Extended attributes are not saved.
    pub fn restore_cursor(&mut self) {
        let buffer = self.service.buffer_mut();
        buffer.x = buffer.saved.x;
        buffer.y = (buffer.saved.y - buffer.ybase).max(0);
        self.attributes.fg = buffer.saved.fg;
        self.attributes.bg = buffer.saved.bg;
        self.charsets.charset = buffer.saved.charset;
        self.restrict_cursor();
    }
}
