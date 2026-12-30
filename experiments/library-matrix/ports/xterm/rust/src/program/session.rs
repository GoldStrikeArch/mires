use mires::ToJs;

use super::Input;
use crate::buffer::attributes::Cell;
use crate::buffer::screen::{Buffer, Options, Screen};
use crate::input::modes::CursorShape;
use crate::terminal::{Data, Terminal};

/// What a run produced: the sizes of everything, a hash over every cell, and on request the text.
#[derive(ToJs)]
#[js(rename_all = "camelCase")]
pub struct Output {
    writes: u32,
    bytes: usize,
    resizes: u32,
    cols: i32,
    rows: i32,
    screen: &'static str,
    cursor: (i32, i32),
    base: i32,
    lines: (usize, usize),
    title: String,
    links: usize,
    replies: usize,
    hash: i32,
    #[js(skip_serializing_if_none)]
    icon: Option<String>,
    #[js(skip_serializing_if_none)]
    answers: Option<Vec<String>>,
    #[js(skip_serializing_if_none)]
    modes: Option<ModesReport>,
    #[js(skip_serializing_if_none)]
    text: Option<Vec<String>>,
}

#[derive(ToJs)]
#[js(rename_all = "camelCase")]
struct ModesReport {
    insert: bool,
    convert_eol: bool,
    application_cursor: bool,
    application_keypad: bool,
    bracketed_paste: bool,
    origin: bool,
    reverse_wraparound: bool,
    send_focus: bool,
    synchronized_output: bool,
    wraparound: bool,
    cursor_hidden: bool,
    cursor_blink: bool,
    cursor_shape: &'static str,
    cursor_shape_blink: bool,
    mouse: &'static str,
    mouse_encoding: &'static str,
}

struct Hash(i32);

impl Hash {
    fn add(&mut self, value: i32) {
        self.0 = self.0.wrapping_mul(31).wrapping_add(value);
    }

    fn add_text(&mut self, text: &str) {
        for unit in text.encode_utf16() {
            self.add(i32::from(unit));
        }
    }

    fn add_lines(&mut self, buffer: &Buffer, start: usize, end: usize) {
        let mut cell = Cell::default();
        for y in start..end {
            // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
            let Some(line) = buffer.lines.get(y).filter(|_| y < buffer.lines.len()) else {
                self.add(-1);
                continue;
            };
            self.add(i32::from(line.is_wrapped));
            self.add(line.len() as i32);
            for x in 0..line.len() {
                line.load_cell(x, &mut cell);
                self.add(cell.content as i32);
                self.add(cell.attributes.fg as i32);
                self.add(cell.attributes.bg as i32);
                if cell.is_combined() {
                    self.add_text(&cell.combined);
                }
                if cell.attributes.has_extended() {
                    self.add(cell.attributes.extended.packed() as i32);
                    self.add(cell.attributes.extended.url_id as i32);
                }
            }
        }
    }

    fn add_buffer(&mut self, buffer: &Buffer, cols: i32) {
        self.add(buffer.x);
        self.add(buffer.y);
        self.add(buffer.ybase);
        self.add(buffer.ydisp);
        self.add(buffer.scroll_top);
        self.add(buffer.scroll_bottom);
        self.add(buffer.saved.x);
        self.add(buffer.saved.y);
        for x in 0..cols as usize {
            self.add(i32::from(buffer.tabs.get(x).copied().unwrap_or(false)));
        }
        self.add(buffer.lines.observer.len() as i32);
        self.add(buffer.lines.len() as i32);
        self.add_lines(buffer, 0, buffer.lines.len());
    }
}

/// The terminal under test and the running record of what it did.
pub struct Session {
    pub terminal: Terminal,
    detail: bool,
    writes: u32,
    bytes: usize,
    resizes: u32,
    reply_count: usize,
    replies: Vec<String>,
    hash: Hash,
}

impl Session {
    pub fn new(input: &Input) -> Self {
        let options = Options {
            scrollback: input.scrollback,
            reflow_cursor_line: input.reflow_cursor_line,
        };
        Self {
            terminal: Terminal::new(options, input.cols, input.rows),
            detail: input.detail,
            writes: 0,
            bytes: 0,
            resizes: 0,
            reply_count: 0,
            replies: Vec::new(),
            hash: Hash(17),
        }
    }

    pub fn write(&mut self, data: &Data) {
        self.terminal.write(data);
        for reply in self.terminal.input.replies.drain(..) {
            self.reply_count += 1;
            self.hash.add_text(&reply);
            if self.detail {
                self.replies.push(reply);
            }
        }
        self.writes += 1;
        self.bytes += data.len();
        let input = &self.terminal.input;
        let buffer = input.buffer();
        self.hash.add(buffer.x);
        self.hash.add(buffer.y);
        self.hash.add(buffer.ybase);
        self.hash.add(buffer.ydisp);
        self.hash.add(buffer.lines.len() as i32);
        self.hash.add(input.dirty.start);
        self.hash.add(input.dirty.end);
    }

    pub fn resize(&mut self, cols: i32, rows: i32) {
        self.terminal.resize(cols, rows);
        self.resizes += 1;
        let service = &self.terminal.input.service;
        let buffer = service.buffer();
        self.hash.add(buffer.x);
        self.hash.add(buffer.y);
        self.hash.add_lines(
            buffer,
            buffer.ybase as usize,
            (buffer.ybase + service.rows) as usize,
        );
    }

    pub fn finish(self) -> Output {
        let Self {
            terminal: Terminal { input, .. },
            detail,
            mut hash,
            ..
        } = self;
        let cols = input.service.cols;
        let buffers = &input.service.buffers;
        hash.add_buffer(&buffers.normal, cols);
        hash.add_buffer(&buffers.alternate, cols);
        hash.add(input.attributes.fg as i32);
        hash.add(input.attributes.bg as i32);
        let table = input.links.borrow();
        for (&id, link) in &table.links {
            hash.add(id as i32);
            hash.add_text(&link.uri);
            for marker in &link.lines {
                hash.add(marker.line());
            }
        }

        let active = buffers.active();
        let modes = &input.modes;
        Output {
            writes: self.writes,
            bytes: self.bytes,
            resizes: self.resizes,
            cols,
            rows: input.service.rows,
            screen: match buffers.active {
                Screen::Normal => "normal",
                Screen::Alternate => "alt",
            },
            cursor: (active.x, active.y),
            base: active.ybase,
            lines: (buffers.normal.lines.len(), buffers.alternate.lines.len()),
            title: input.window_title.clone(),
            links: table.links.len(),
            replies: self.reply_count,
            hash: hash.0,
            icon: detail.then(|| input.icon_name.clone()),
            answers: detail.then_some(self.replies),
            modes: detail.then(|| ModesReport {
                insert: modes.insert,
                convert_eol: input.convert_eol,
                application_cursor: modes.application_cursor_keys,
                application_keypad: modes.application_keypad,
                bracketed_paste: modes.bracketed_paste,
                origin: modes.origin,
                reverse_wraparound: modes.reverse_wraparound,
                send_focus: modes.send_focus,
                synchronized_output: modes.synchronized_output,
                wraparound: modes.wraparound,
                cursor_hidden: input.cursor_hidden,
                cursor_blink: input.cursor_blink,
                cursor_shape: modes.cursor_shape.map_or("default", CursorShape::name),
                cursor_shape_blink: modes.cursor_shape_blink,
                mouse: input.mouse_protocol.name(),
                mouse_encoding: input.mouse_encoding.name(),
            }),
            text: detail.then(|| {
                (0..active.lines.len())
                    .map(|y| {
                        active
                            .lines
                            .get(y)
                            .map_or_else(String::new, |line| line.to_text())
                    })
                    .collect()
            }),
        }
    }
}
