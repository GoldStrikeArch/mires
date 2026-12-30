//! Titles, links and answers to queries.

use super::handler::InputHandler;
use super::modes::{MouseEncoding, MouseProtocol};
use crate::buffer::links;
use crate::buffer::screen::Screen;
use crate::parser::params::Params;

/// What DECRQM answers for a mode.
#[derive(Clone, Copy)]
enum ModeState {
    NotRecognized = 0,
    Set = 1,
    Reset = 2,
    PermanentlySet = 3,
    PermanentlyReset = 4,
}

impl From<bool> for ModeState {
    fn from(value: bool) -> Self {
        if value {
            Self::Set
        } else {
            Self::Reset
        }
    }
}

impl InputHandler {
    fn reply(&mut self, answer: String) {
        self.replies.push(answer);
    }

    pub fn device_attributes_primary(&mut self, params: &Params) -> bool {
        if params.get(0) == 0 {
            self.reply("\x1b[?1;2c".to_owned());
        }
        true
    }

    pub fn device_attributes_secondary(&mut self, params: &Params) -> bool {
        if params.get(0) == 0 {
            self.reply("\x1b[>0;276;0c".to_owned());
        }
        true
    }

    pub fn device_status(&mut self, params: &Params) -> bool {
        match params.get(0) {
            5 => self.reply("\x1b[0n".to_owned()),
            6 => self.report_cursor(""),
            _ => {}
        }
        true
    }

    pub fn device_status_private(&mut self, params: &Params) -> bool {
        if params.get(0) == 6 {
            self.report_cursor("?");
        }
        true
    }

    fn report_cursor(&mut self, prefix: &str) {
        let buffer = self.buffer();
        let answer = format!("\x1b[{prefix}{};{}R", buffer.y + 1, buffer.x + 1);
        self.reply(answer);
    }

    pub fn request_mode(&mut self, params: &Params) -> bool {
        let mode = params.get(0);
        let state = match mode {
            2 => ModeState::PermanentlyReset,
            4 => self.modes.insert.into(),
            12 => ModeState::PermanentlySet,
            20 => self.convert_eol.into(),
            _ => ModeState::NotRecognized,
        };
        self.reply(format!("\x1b[{mode};{}$y", state as u8));
        true
    }

    pub fn request_mode_private(&mut self, params: &Params) -> bool {
        let mode = params.get(0);
        let state = match mode {
            1 => self.modes.application_cursor_keys.into(),
            6 => self.modes.origin.into(),
            7 => self.modes.wraparound.into(),
            8 => ModeState::PermanentlySet,
            9 => (self.mouse_protocol == MouseProtocol::X10).into(),
            12 => self.cursor_blink.into(),
            25 => (!self.cursor_hidden).into(),
            45 => self.modes.reverse_wraparound.into(),
            66 => self.modes.application_keypad.into(),
            67 | 1005 | 1015 => ModeState::PermanentlyReset,
            1000 => (self.mouse_protocol == MouseProtocol::Vt200).into(),
            1002 => (self.mouse_protocol == MouseProtocol::Drag).into(),
            1003 => (self.mouse_protocol == MouseProtocol::Any).into(),
            1004 => self.modes.send_focus.into(),
            1006 => (self.mouse_encoding == MouseEncoding::Sgr).into(),
            1016 => (self.mouse_encoding == MouseEncoding::SgrPixels).into(),
            1048 => ModeState::Set,
            47 | 1047 | 1049 => (self.service.buffers.active == Screen::Alternate).into(),
            2004 => self.modes.bracketed_paste.into(),
            2026 => self.modes.synchronized_output.into(),
            _ => ModeState::NotRecognized,
        };
        self.reply(format!("\x1b[?{mode};{}$y", state as u8));
        true
    }

    /// DECRQSS.
    pub fn request_status_string(&mut self, request: &str) -> bool {
        let status = match request {
            "\"q" => format!("P1$r{}\"q", u8::from(self.attributes.is_protected())),
            "\"p" => "P1$r61;1\"p".to_owned(),
            "r" => {
                let buffer = self.buffer();
                format!(
                    "P1$r{};{}r",
                    buffer.scroll_top + 1,
                    buffer.scroll_bottom + 1
                )
            }
            "m" => "P1$r0m".to_owned(),
            // The style option is a block, 2, or 1 if it blinks.
            " q" => format!("P1$r{} q", 2 - u8::from(self.cursor_blink)),
            _ => "P0$r".to_owned(),
        };
        self.reply(format!("\x1b{status}\x1b\\"));
        true
    }

    pub fn set_title(&mut self, data: &str) -> bool {
        self.window_title = data.to_owned();
        true
    }

    pub fn set_icon_name(&mut self, data: &str) -> bool {
        self.icon_name = data.to_owned();
        true
    }

    /// OSC 8: `params;uri` opens a link and `;` closes it.
    pub fn set_hyperlink(&mut self, data: &str) -> bool {
        let Some((params, uri)) = data.split_once(';') else {
            return true;
        };
        let params = params.trim();
        if !uri.is_empty() {
            self.open_hyperlink(params, uri);
            return true;
        }
        if !params.is_empty() {
            return false;
        }
        self.close_hyperlink();
        true
    }

    fn open_hyperlink(&mut self, params: &str, uri: &str) {
        if self.attributes.extended.url_id != 0 {
            self.close_hyperlink();
        }
        let id = params
            .split(':')
            .find_map(|param| param.strip_prefix("id="))
            .filter(|id| !id.is_empty());
        let buffer = self.service.buffer_mut();
        let row = buffer.row(buffer.y) as i32;
        self.attributes.extended.url_id =
            links::register(&self.links, &mut buffer.lines.observer, id, uri, row);
        self.attributes.update_extended();
    }

    fn close_hyperlink(&mut self) {
        self.attributes.extended.url_id = 0;
        self.attributes.update_extended();
    }
}
