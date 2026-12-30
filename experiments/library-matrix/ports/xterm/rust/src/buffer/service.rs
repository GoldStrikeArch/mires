use super::attributes::Attributes;
use super::line::BufferLine;
use super::links::SharedLinks;
use super::screen::{Buffer, BufferSet, Options};

/// The size of the terminal, its screens, and scrolling.
pub struct BufferService {
    pub cols: i32,
    pub rows: i32,
    pub buffers: BufferSet,
    options: Options,
    links: SharedLinks,
    /// Copied for every scrolled line while the erase colour stays the same.
    cached_blank_line: Option<BufferLine>,
}

impl BufferService {
    pub fn new(options: Options, links: SharedLinks, cols: i32, rows: i32) -> Self {
        let buffers = BufferSet::new(options, &links, cols, rows);
        Self {
            cols,
            rows,
            buffers,
            options,
            links,
            cached_blank_line: None,
        }
    }

    pub fn buffer(&self) -> &Buffer {
        self.buffers.active()
    }

    pub fn buffer_mut(&mut self) -> &mut Buffer {
        self.buffers.active_mut()
    }

    pub fn resize(&mut self, cols: i32, rows: i32) {
        self.cols = cols;
        self.rows = rows;
        self.buffers.resize(cols, rows);
    }

    pub fn reset(&mut self) {
        self.buffers = BufferSet::new(self.options, &self.links, self.cols, self.rows);
    }

    /// Scrolls the scroll region up by one line. The top line goes to the scrollback if the
    /// region starts at the top of the screen.
    pub fn scroll(&mut self, erase: &Attributes, is_wrapped: bool) {
        let cols = self.cols as usize;
        let buffer = self.buffers.active_mut();
        let mut blank = match self.cached_blank_line.take() {
            Some(line) if line.is_blank_for(cols, erase) => line,
            _ => buffer.blank_line(erase, is_wrapped),
        };
        blank.is_wrapped = is_wrapped;

        let top = buffer.row(buffer.scroll_top);
        let bottom = buffer.row(buffer.scroll_bottom);
        if buffer.scroll_top == 0 {
            let will_trim = buffer.lines.is_full();
            if bottom + 1 != buffer.lines.len() {
                buffer.lines.insert(bottom + 1, blank.clone());
            } else if will_trim {
                if let Some(line) = buffer.lines.recycle() {
                    line.copy_from(&blank);
                }
            } else {
                buffer.lines.push(blank.clone());
            }
            if !will_trim {
                buffer.ybase += 1;
            }
        } else {
            buffer.lines.shift_down(top + 1, bottom - top);
            buffer.lines.set(bottom, Some(blank.clone()));
        }
        buffer.ydisp = buffer.ybase;
        self.cached_blank_line = Some(blank);
    }
}
