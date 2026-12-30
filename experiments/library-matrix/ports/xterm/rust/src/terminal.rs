use crate::buffer::screen::Options;
use crate::input::decoder::{Utf16Decoder, Utf8Decoder};
use crate::input::handler::InputHandler;
use crate::input::handlers;
use crate::parser::escape::EscapeSequenceParser;

/// Code points decoded and parsed at a time.
const MAX_PARSE_BUFFER_LENGTH: usize = 131_072;

const MINIMUM_COLS: i32 = 2;
const MINIMUM_ROWS: i32 = 1;

pub enum Data<'a> {
    Utf8(&'a [u8]),
    Utf16(&'a [u16]),
}

impl Data<'_> {
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(bytes) => bytes.len(),
            Self::Utf16(units) => units.len(),
        }
    }
}

/// The terminal core: bytes in, a grid of cells out.
pub struct Terminal {
    pub input: InputHandler,
    parser: EscapeSequenceParser,
    parse_buffer: Vec<u32>,
    utf16: Utf16Decoder,
    utf8: Utf8Decoder,
}

impl Terminal {
    pub fn new(options: Options, cols: i32, rows: i32) -> Self {
        let mut parser = EscapeSequenceParser::new();
        handlers::register(&mut parser);
        Self {
            input: InputHandler::new(options, cols.max(MINIMUM_COLS), rows.max(MINIMUM_ROWS)),
            parser,
            parse_buffer: vec![0; 4096],
            utf16: Utf16Decoder::default(),
            utf8: Utf8Decoder::default(),
        }
    }

    pub fn write(&mut self, data: &Data) {
        let needed = data.len().min(MAX_PARSE_BUFFER_LENGTH);
        if self.parse_buffer.len() < needed {
            self.parse_buffer = vec![0; needed];
        }
        let y = self.input.buffer().y;
        self.input.dirty.clear(y);
        match data {
            Data::Utf8(bytes) => {
                for bytes in bytes.chunks(MAX_PARSE_BUFFER_LENGTH) {
                    let length = self.utf8.decode(bytes, &mut self.parse_buffer);
                    self.parser
                        .parse(&self.parse_buffer[..length], &mut self.input);
                }
            }
            Data::Utf16(units) => {
                for units in units.chunks(MAX_PARSE_BUFFER_LENGTH) {
                    let length = self.utf16.decode(units, &mut self.parse_buffer);
                    self.parser
                        .parse(&self.parse_buffer[..length], &mut self.input);
                }
            }
        }
    }

    pub fn resize(&mut self, cols: i32, rows: i32) {
        let service = &mut self.input.service;
        if cols == service.cols && rows == service.rows {
            return;
        }
        service.resize(cols.max(MINIMUM_COLS), rows.max(MINIMUM_ROWS));
    }
}
