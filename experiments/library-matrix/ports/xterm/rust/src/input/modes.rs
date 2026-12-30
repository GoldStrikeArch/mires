//! The modes of the terminal and the sequences that change them.

use super::charsets::CharsetService;
use super::handler::InputHandler;
use crate::buffer::attributes::Attributes;
use crate::buffer::screen::SavedCursor;
use crate::parser::params::Params;

/// Mouse tracking protocols, by the events they report.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum MouseProtocol {
    #[default]
    None,
    X10,
    Vt200,
    Drag,
    Any,
}

impl MouseProtocol {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::X10 => "X10",
            Self::Vt200 => "VT200",
            Self::Drag => "DRAG",
            Self::Any => "ANY",
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum MouseEncoding {
    #[default]
    Default,
    Sgr,
    SgrPixels,
}

impl MouseEncoding {
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "DEFAULT",
            Self::Sgr => "SGR",
            Self::SgrPixels => "SGR_PIXELS",
        }
    }
}

#[derive(Clone, Copy)]
pub enum CursorShape {
    Block,
    Underline,
    Bar,
}

impl CursorShape {
    pub fn name(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::Underline => "underline",
            Self::Bar => "bar",
        }
    }
}

/// The modes that DECSTR and RIS reset.
pub struct Modes {
    pub insert: bool,
    pub application_cursor_keys: bool,
    pub application_keypad: bool,
    pub bracketed_paste: bool,
    pub origin: bool,
    pub reverse_wraparound: bool,
    pub send_focus: bool,
    pub synchronized_output: bool,
    pub wraparound: bool,
    pub cursor_shape: Option<CursorShape>,
    pub cursor_shape_blink: bool,
}

impl Default for Modes {
    fn default() -> Self {
        Self {
            insert: false,
            application_cursor_keys: false,
            application_keypad: false,
            bracketed_paste: false,
            origin: false,
            reverse_wraparound: false,
            send_focus: false,
            synchronized_output: false,
            wraparound: true,
            cursor_shape: None,
            cursor_shape_blink: false,
        }
    }
}

impl InputHandler {
    /// SM and RM.
    pub fn change_mode(&mut self, params: &Params, enabled: bool) -> bool {
        for index in 0..params.len() {
            match params.get(index) {
                4 => self.modes.insert = enabled,
                20 => self.convert_eol = enabled,
                _ => {}
            }
        }
        true
    }

    /// DECSET and DECRST.
    pub fn change_mode_private(&mut self, params: &Params, enabled: bool) -> bool {
        for index in 0..params.len() {
            let mode = params.get(index);
            match mode {
                1 => self.modes.application_cursor_keys = enabled,
                2 if enabled => {
                    for level in 0..4 {
                        self.charsets.designate(level, None);
                    }
                }
                6 => {
                    self.modes.origin = enabled;
                    self.set_cursor(0, 0);
                }
                7 => self.modes.wraparound = enabled,
                12 => self.cursor_blink = enabled,
                25 => self.cursor_hidden = !enabled,
                45 => self.modes.reverse_wraparound = enabled,
                66 => self.modes.application_keypad = enabled,
                9 | 1000 | 1002 | 1003 => {
                    self.mouse_protocol = match mode {
                        _ if !enabled => MouseProtocol::None,
                        9 => MouseProtocol::X10,
                        1000 => MouseProtocol::Vt200,
                        1002 => MouseProtocol::Drag,
                        _ => MouseProtocol::Any,
                    }
                }
                1004 => self.modes.send_focus = enabled,
                1006 | 1016 => {
                    self.mouse_encoding = match mode {
                        _ if !enabled => MouseEncoding::Default,
                        1006 => MouseEncoding::Sgr,
                        _ => MouseEncoding::SgrPixels,
                    }
                }
                47 | 1047 | 1049 if enabled => {
                    if mode == 1049 {
                        self.save_cursor();
                    }
                    let erase = self.erase_attributes();
                    if self.service.buffers.activate_alternate(&erase) {
                        self.mark_scroll_region();
                    }
                }
                47 | 1047 | 1049 => {
                    if self.service.buffers.activate_normal() {
                        self.mark_scroll_region();
                    }
                    if mode == 1049 {
                        self.restore_cursor();
                    }
                }
                1048 if enabled => self.save_cursor(),
                1048 => self.restore_cursor(),
                2004 => self.modes.bracketed_paste = enabled,
                2026 => self.modes.synchronized_output = enabled,
                _ => {}
            }
        }
        true
    }

    /// DECSCUSR.
    pub fn set_cursor_style(&mut self, params: &Params) -> bool {
        let style = params.get(0);
        if style == 0 {
            self.modes.cursor_shape = None;
            self.modes.cursor_shape_blink = false;
            return true;
        }
        match style {
            1 | 2 => self.modes.cursor_shape = Some(CursorShape::Block),
            3 | 4 => self.modes.cursor_shape = Some(CursorShape::Underline),
            5 | 6 => self.modes.cursor_shape = Some(CursorShape::Bar),
            _ => {}
        }
        self.modes.cursor_shape_blink = style % 2 == 1;
        true
    }

    /// DECSTR.
    pub fn soft_reset(&mut self) -> bool {
        self.cursor_hidden = false;
        self.attributes = Attributes::default();
        self.modes = Modes::default();
        self.charsets = CharsetService::default();
        let rows = self.service.rows;
        let buffer = self.buffer_mut();
        buffer.scroll_top = 0;
        buffer.scroll_bottom = rows - 1;
        buffer.saved = SavedCursor {
            y: buffer.ybase,
            ..SavedCursor::default()
        };
        true
    }
}
