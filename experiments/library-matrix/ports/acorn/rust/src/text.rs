//! JavaScript string values. Escapes can name lone surrogates, which UTF-8 cannot hold.

use std::borrow::Cow;

/// A string value: UTF-8 (borrowed from the source where no escape changed it), or UTF-16 when it
/// holds a lone surrogate.
#[derive(Clone)]
pub enum Text<'a> {
    Utf8(Cow<'a, str>),
    Utf16(Vec<u16>),
}

impl Text<'_> {
    pub fn is_well_formed(&self) -> bool {
        matches!(self, Self::Utf8(_))
    }

    pub fn to_string_lossy(&self) -> Cow<'_, str> {
        match self {
            Self::Utf8(text) => Cow::Borrowed(text),
            Self::Utf16(units) => Cow::Owned(String::from_utf16_lossy(units)),
        }
    }

    pub fn is_utf8(&self, expected: &str) -> bool {
        matches!(self, Self::Utf8(text) if text == expected)
    }
}

/// Builds a `Text` from source chunks and the values of escapes.
#[derive(Default)]
pub struct TextBuilder {
    text: String,
    /// Takes over from `text` at the first surrogate, so `\ud83d\ude00` still joins into one
    /// character.
    units: Option<Vec<u16>>,
}

impl TextBuilder {
    pub fn push_str(&mut self, chunk: &str) {
        match &mut self.units {
            None => self.text.push_str(chunk),
            Some(units) => units.extend(chunk.encode_utf16()),
        }
    }

    pub fn push_code(&mut self, code: u32) {
        match (char::from_u32(code), &mut self.units) {
            (Some(char), None) => self.text.push(char),
            (Some(char), Some(units)) => units.extend_from_slice(char.encode_utf16(&mut [0; 2])),
            (None, units) => units
                .get_or_insert_with(|| self.text.encode_utf16().collect())
                .push(code as u16),
        }
    }

    pub fn finish<'a>(self) -> Text<'a> {
        match self.units {
            None => Text::Utf8(Cow::Owned(self.text)),
            Some(units) => match String::from_utf16(&units) {
                Ok(text) => Text::Utf8(Cow::Owned(text)),
                Err(_) => Text::Utf16(units),
            },
        }
    }
}
