use std::rc::Rc;

use super::charsets::CharsetService;
use super::modes::{Modes, MouseEncoding, MouseProtocol};
use super::unicode::CharProperties;
use crate::buffer::attributes::{color, Attributes, Cell};
use crate::buffer::links::SharedLinks;
use crate::buffer::screen::{Buffer, Options};
use crate::buffer::service::BufferService;

/// The rows a write has touched, for a renderer.
#[derive(Default)]
pub struct DirtyRows {
    pub start: i32,
    pub end: i32,
}

impl DirtyRows {
    pub fn clear(&mut self, y: i32) {
        self.start = y;
        self.end = y;
    }

    pub fn mark(&mut self, y: i32) {
        if y < self.start {
            self.start = y;
        } else if y > self.end {
            self.end = y;
        }
    }

    pub fn mark_range(&mut self, first: i32, last: i32) {
        self.start = self.start.min(first.min(last));
        self.end = self.end.max(first.max(last));
    }
}

/// The state that sequences act on. The handlers are grouped by topic in the sibling modules.
pub struct InputHandler {
    pub service: BufferService,
    pub links: SharedLinks,
    pub charsets: CharsetService,
    pub attributes: Attributes,
    pub dirty: DirtyRows,
    /// The character that a combining character would join, if one was just printed.
    pub preceding: CharProperties,
    pub modes: Modes,
    pub mouse_protocol: MouseProtocol,
    pub mouse_encoding: MouseEncoding,
    /// These survive a reset.
    pub cursor_hidden: bool,
    pub convert_eol: bool,
    pub cursor_blink: bool,
    pub window_title: String,
    pub icon_name: String,
    /// Answers to queries, in order.
    pub replies: Vec<String>,
}

impl InputHandler {
    pub fn new(options: Options, cols: i32, rows: i32) -> Self {
        let links = SharedLinks::default();
        Self {
            service: BufferService::new(options, Rc::clone(&links), cols, rows),
            links,
            charsets: CharsetService::default(),
            attributes: Attributes::default(),
            dirty: DirtyRows::default(),
            preceding: CharProperties::NONE,
            modes: Modes::default(),
            mouse_protocol: MouseProtocol::None,
            mouse_encoding: MouseEncoding::Default,
            cursor_hidden: false,
            convert_eol: false,
            cursor_blink: false,
            window_title: String::new(),
            icon_name: String::new(),
            replies: Vec::new(),
        }
    }

    /// RIS.
    pub fn reset(&mut self) {
        self.attributes = Attributes::default();
        self.service.reset();
        self.mark_scroll_region();
        self.charsets = CharsetService::default();
        self.modes = Modes::default();
        self.mouse_protocol = MouseProtocol::None;
        self.mouse_encoding = MouseEncoding::Default;
    }

    pub fn buffer(&self) -> &Buffer {
        self.service.buffer()
    }

    pub fn buffer_mut(&mut self) -> &mut Buffer {
        self.service.buffer_mut()
    }

    /// Erased cells keep the background colour and nothing else.
    pub fn erase_attributes(&self) -> Attributes {
        Attributes {
            bg: self.attributes.bg & (color::MODE_MASK | color::RGB_MASK),
            ..Attributes::default()
        }
    }

    pub fn erase_cell(&self) -> Cell {
        Cell::null(self.erase_attributes())
    }

    pub fn mark_cursor_row(&mut self) {
        self.dirty.mark(self.service.buffer().y);
    }

    pub fn mark_scroll_region(&mut self) {
        let buffer = self.service.buffer();
        self.dirty
            .mark_range(buffer.scroll_top, buffer.scroll_bottom);
    }

    pub fn scroll(&mut self, is_wrapped: bool) {
        let erase = self.erase_attributes();
        self.service.scroll(&erase, is_wrapped);
        self.mark_scroll_region();
    }

    /// Moves the cursor into the screen, or into the scroll region in origin mode.
    pub fn restrict_cursor(&mut self) {
        self.restrict_cursor_to(self.service.cols - 1);
    }

    pub fn restrict_cursor_to(&mut self, max_col: i32) {
        let origin = self.modes.origin;
        let rows = self.service.rows;
        let buffer = self.service.buffer_mut();
        buffer.x = buffer.x.max(0).min(max_col);
        buffer.y = if origin {
            buffer.y.max(buffer.scroll_top).min(buffer.scroll_bottom)
        } else {
            buffer.y.max(0).min(rows - 1)
        };
        self.mark_cursor_row();
    }

    pub fn set_cursor(&mut self, x: i32, y: i32) {
        self.mark_cursor_row();
        let origin = self.modes.origin;
        let buffer = self.service.buffer_mut();
        buffer.x = x;
        buffer.y = if origin {
            buffer.scroll_top.saturating_add(y)
        } else {
            y
        };
        self.restrict_cursor();
        self.mark_cursor_row();
    }

    pub fn move_cursor(&mut self, x: i32, y: i32) {
        self.restrict_cursor();
        let buffer = self.service.buffer();
        self.set_cursor(buffer.x.saturating_add(x), buffer.y.saturating_add(y));
    }
}
