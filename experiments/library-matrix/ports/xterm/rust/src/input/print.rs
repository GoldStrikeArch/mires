//! Printing characters into the grid.

use super::handler::InputHandler;
use super::unicode::CharProperties;
use crate::buffer::attributes::{Attributes, Cell};
use crate::buffer::links;
use crate::parser::params::Params;

impl InputHandler {
    pub fn print(&mut self, data: &[u32]) {
        if data.is_empty() {
            self.mark_cursor_row();
            return;
        }
        let charset = self.charsets.charset;
        let cols = self.service.cols;
        let wraparound = self.modes.wraparound;
        let insert = self.modes.insert;
        let attributes = self.attributes;
        let link = attributes.extended.url_id;
        let mut preceding = self.preceding;

        self.mark_cursor_row();
        let (mut x, mut line) = self.service.buffer_mut().cursor_line();
        // Printing over the second half of a wide character clears the first.
        if *x > 0 && line.width(*x as usize - 1) == 2 {
            line.set_codepoint(*x as usize - 1, 0, 1, &attributes);
        }

        for &codepoint in data {
            let codepoint = match (charset, char::from_u32(codepoint)) {
                (Some(charset), Some(char)) if codepoint < 127 => {
                    charset.translate(char).unwrap_or(char) as u32
                }
                _ => codepoint,
            };
            let properties = CharProperties::of(codepoint, preceding);
            let width = properties.width() as i32;
            let should_join = properties.should_join();
            let old_width = if should_join {
                preceding.width() as i32
            } else {
                0
            };
            preceding = properties;

            if link != 0 {
                self.mark_linked_row(link);
                (x, line) = self.service.buffer_mut().cursor_line();
            }

            if *x + width - old_width > cols {
                if wraparound {
                    self.wrap(old_width, &attributes);
                    (x, line) = self.service.buffer_mut().cursor_line();
                } else {
                    *x = cols - 1;
                    if width == 2 {
                        continue;
                    }
                }
            }

            if should_join && *x > 0 {
                let offset = if line.width(*x as usize - 1) > 0 {
                    1
                } else {
                    2
                };
                if let Ok(index) = usize::try_from(*x - offset) {
                    line.add_codepoint(index, codepoint, width as u32);
                }
                for _ in 0..width - old_width {
                    line.set_codepoint(*x as usize, 0, 0, &attributes);
                    *x += 1;
                }
                continue;
            }

            if insert {
                line.insert_cells(
                    *x as usize,
                    (width - old_width) as usize,
                    &Cell::null(attributes),
                );
                if line.width(cols as usize - 1) == 2 {
                    line.set_codepoint(cols as usize - 1, 0, 1, &attributes);
                }
            }

            line.set_codepoint(*x as usize, codepoint, width as u32, &attributes);
            *x += 1;
            for _ in 1..width {
                line.set_codepoint(*x as usize, 0, 0, &attributes);
                *x += 1;
            }
        }

        // What is left of a wide character whose first half was overwritten.
        let col = *x as usize;
        if *x < cols && line.width(col) == 0 && !line.has_content(col) {
            line.set_codepoint(col, 0, 1, &attributes);
        }
        self.preceding = preceding;
        self.mark_cursor_row();
    }

    fn mark_linked_row(&mut self, link: links::LinkId) {
        let buffer = self.service.buffer_mut();
        let row = buffer.row(buffer.y) as i32;
        links::add_line(&self.links, &mut buffer.lines.observer, link, row);
    }

    /// Continues on the next row. The last `old_width` cells move along when the character that
    /// is being extended no longer fits.
    fn wrap(&mut self, old_width: i32, attributes: &Attributes) {
        let (cols, rows) = (self.service.cols, self.service.rows);
        let buffer = self.service.buffer_mut();
        let old_col = buffer.x - old_width;
        let old_row = buffer.row(buffer.y);
        buffer.x = old_width;
        buffer.y += 1;
        let scrolls = buffer.y == buffer.scroll_bottom + 1;
        if scrolls {
            buffer.y -= 1;
            self.scroll(true);
        } else {
            buffer.y = buffer.y.min(rows - 1);
            buffer.line_mut(buffer.y).is_wrapped = true;
        }

        // The old line is now the one above. It is the same line if there is no other to go to:
        // on the last row below a scroll region, or in a list of one line.
        let buffer = self.service.buffer_mut();
        let row = buffer.row(buffer.y);
        let is_above = row != old_row || (scrolls && buffer.lines.max_length() > 1);
        let old_row = if is_above { row - 1 } else { row };
        if old_width > 0 {
            buffer.copy_cells((old_row, old_col as usize), (row, 0), old_width as usize);
        }
        if let Some(old_line) = buffer.lines.get_mut(old_row) {
            for col in old_col..cols {
                old_line.set_codepoint(col as usize, 0, 1, attributes);
            }
        }
    }

    /// REP.
    pub fn repeat_preceding_character(&mut self, params: &Params) -> bool {
        if self.preceding == CharProperties::NONE {
            return true;
        }
        let count = params.count() as usize;
        let buffer = self.service.buffer_mut();
        let x = buffer.x - self.preceding.width() as i32;
        let line = buffer.line_mut(buffer.y);
        let text = usize::try_from(x).map(|x| line.text(x)).unwrap_or_default();
        let codepoints: Vec<u32> = text.chars().map(u32::from).collect();
        self.print(&codepoints.repeat(count));
        true
    }
}
