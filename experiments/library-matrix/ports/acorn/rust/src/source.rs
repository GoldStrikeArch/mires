//! The source text. Rust strings are UTF-8, so the parser works on byte offsets and converts to
//! the UTF-16 offsets of the contract where a position leaves it.

use crate::chars::{is_line_break, is_white_space};

#[derive(Clone, Copy, Default)]
pub struct Position {
    pub line: u32,
    pub column: usize,
}

#[derive(Clone)]
pub struct SourceLocation {
    pub start: Position,
    pub end: Position,
}

pub struct Source<'a> {
    pub text: &'a str,
    bytes: &'a [u8],
    /// For every non-ASCII character, its end and how many more bytes than UTF-16 units precede
    /// that point. Empty for ASCII text.
    wide: Vec<(usize, usize)>,
}

impl<'a> Source<'a> {
    pub fn new(text: &'a str) -> Self {
        let mut wide = Vec::new();
        if !text.is_ascii() {
            let mut surplus = 0;
            for (start, char) in text.char_indices().filter(|(_, char)| !char.is_ascii()) {
                surplus += char.len_utf8() - char.len_utf16();
                wide.push((start + char.len_utf8(), surplus));
            }
        }
        Self {
            text,
            bytes: text.as_bytes(),
            wide,
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn utf16_offset(&self, offset: usize) -> usize {
        match self.wide.partition_point(|&(end, _)| end <= offset) {
            0 => offset,
            count => offset - self.wide[count - 1].1,
        }
    }

    pub fn byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(offset).copied()
    }

    pub fn char(&self, offset: usize) -> Option<char> {
        match self.byte(offset)? {
            byte @ 0..=0x7f => Some(char::from(byte)),
            _ => self.text[offset..].chars().next(),
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> &'a str {
        &self.text[start..end]
    }

    pub fn starts_with(&self, offset: usize, prefix: &str) -> bool {
        self.bytes[offset.min(self.len())..].starts_with(prefix.as_bytes())
    }

    pub fn find(&self, offset: usize, needle: &str) -> Option<usize> {
        self.text
            .get(offset..)?
            .find(needle)
            .map(|found| offset + found)
    }

    /// The offset after the first line break in `from..end`; CRLF is one break.
    pub fn next_line_break(&self, from: usize, end: usize) -> Option<usize> {
        let mut offset = from;
        while offset < end {
            match self.bytes[offset] {
                b'\n' => return Some(offset + 1),
                b'\r' if offset + 1 < end && self.bytes[offset + 1] == b'\n' => {
                    return Some(offset + 2)
                }
                b'\r' => return Some(offset + 1),
                0xe2 if self.char(offset).is_some_and(is_line_break) => return Some(offset + 3),
                _ => offset += 1,
            }
        }
        None
    }

    pub fn has_line_break(&self, from: usize, end: usize) -> bool {
        self.next_line_break(from, end).is_some()
    }

    /// acorn's `getLineInfo`: the line and UTF-16 column of `offset`.
    pub fn line_info(&self, offset: usize) -> Position {
        let mut line = 1;
        let mut start = 0;
        while let Some(next) = self.next_line_break(start, offset) {
            line += 1;
            start = next;
        }
        Position {
            line,
            column: self.utf16_offset(offset) - self.utf16_offset(start),
        }
    }

    pub fn line_end(&self, from: usize) -> usize {
        let mut offset = from;
        while let Some(char) = self.char(offset) {
            if is_line_break(char) {
                break;
            }
            offset += char.len_utf8();
        }
        offset
    }

    fn white_space_end(&self, from: usize) -> usize {
        let mut offset = from;
        while let Some(char) = self.char(offset).filter(|&char| is_white_space(char)) {
            offset += char.len_utf8();
        }
        offset
    }

    /// The end of the white space and comments at `from`: acorn's `skipWhitespace` and
    /// `skipWhitespaceModule` regular expressions, which it uses to look ahead. HTML-like comments
    /// exist only in scripts.
    pub fn space_end(&self, from: usize, in_module: bool) -> usize {
        let mut offset = from;
        while let Some(char) = self.char(offset) {
            match char {
                '/' if self.starts_with(offset, "//") => offset = self.line_end(offset + 2),
                '/' if self.starts_with(offset, "/*") => match self.find(offset + 2, "*/") {
                    Some(end) => offset = end + 2,
                    None => break,
                },
                '<' if !in_module && self.starts_with(offset, "<!--") => {
                    offset = self.line_end(offset + 4)
                }
                _ if !in_module && is_line_break(char) => {
                    offset = self.white_space_end(offset);
                    let arrow = offset + usize::from(self.byte(offset) == Some(b':'));
                    if self.starts_with(arrow, "-->") {
                        offset = self.line_end(arrow + 3);
                    }
                }
                _ if is_white_space(char) => offset += char.len_utf8(),
                _ => break,
            }
        }
        offset
    }
}
