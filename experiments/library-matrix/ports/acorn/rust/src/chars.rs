//! Character classes: identifiers, line breaks and white space.

use std::cmp::Ordering;

use crate::unicode_tables::{ASTRAL_PART, ASTRAL_START, IDENTIFIER_PART, IDENTIFIER_START};

fn in_ranges(code: u32, ranges: &[(u16, u16)]) -> bool {
    ranges
        .binary_search_by(|&(low, high)| {
            if u32::from(high) < code {
                Ordering::Less
            } else if u32::from(low) > code {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// Linear in `code`, like acorn's: astral identifiers are assumed to be rare.
fn in_astral_set(code: u32, set: &[u32]) -> bool {
    let mut position = 0x10000;
    for pair in set.chunks_exact(2) {
        position += pair[0];
        if position > code {
            return false;
        }
        position += pair[1];
        if position >= code {
            return true;
        }
    }
    false
}

pub fn is_identifier_start(code: u32, astral: bool) -> bool {
    match code {
        0x24 | 0x41..=0x5a | 0x5f | 0x61..=0x7a => true,
        0..=0xa9 => false,
        0xaa..=0xffff => in_ranges(code, IDENTIFIER_START),
        _ => astral && in_astral_set(code, ASTRAL_START),
    }
}

pub fn is_identifier_part(code: u32, astral: bool) -> bool {
    match code {
        0x24 | 0x30..=0x39 | 0x41..=0x5a | 0x5f | 0x61..=0x7a => true,
        0..=0xa9 => false,
        0xaa..=0xffff => in_ranges(code, IDENTIFIER_PART),
        _ => astral && (in_astral_set(code, ASTRAL_START) || in_astral_set(code, ASTRAL_PART)),
    }
}

pub fn is_line_break(char: char) -> bool {
    matches!(char, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

/// The characters of `\s` in a JavaScript regular expression.
pub fn is_white_space(char: char) -> bool {
    match char {
        '\t'..='\r' | ' ' => true,
        '\0'..='\u{9f}' => false,
        '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' => true,
        '\u{202f}' | '\u{205f}' | '\u{3000}' | '\u{feff}' => true,
        _ => false,
    }
}
