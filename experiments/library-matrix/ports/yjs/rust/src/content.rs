//! The contents of an item: yjs/src/structs/Content*.js.

use alloc::string::String;
use alloc::vec::Vec;

use crate::lib0::{Decoder, Encoder};
use crate::store::StructStore;
use crate::types::{TypeId, TypeRef};
use crate::value::{ElementRef, Value};

/// A text with its number of UTF-16 units, in which Yjs counts.
pub struct ContentString {
    pub text: String,
    units: u32,
}

impl ContentString {
    pub fn new(text: String) -> Self {
        let units = utf16_len(&text);
        Self { text, units }
    }

    fn split_off(&mut self, offset: u32) -> Self {
        let units = self.units - offset;
        let text = if self.text.len() == self.units as usize {
            // one byte per unit
            self.text.split_off(offset as usize)
        } else {
            let (at, is_in_pair) = byte_offset(&self.text, offset);
            let right = self.text.split_off(at);
            if is_in_pair {
                // The split goes through a surrogate pair: both halves become U+FFFD.
                self.text.push('\u{fffd}');
                let mut text = String::from("\u{fffd}");
                text.push_str(&right['\u{10000}'.len_utf8()..]);
                text
            } else {
                right
            }
        };
        self.units = offset;
        Self { text, units }
    }

    fn write(&self, encoder: &mut Encoder, offset: u32) {
        if offset == 0 {
            encoder.write_var_string(&self.text);
        } else {
            let mut left = Self {
                text: self.text.clone(),
                units: self.units,
            };
            encoder.write_var_string(&left.split_off(offset).text);
        }
    }
}

pub fn utf16_len(text: &str) -> u32 {
    text.encode_utf16().count() as u32
}

/// The byte where UTF-16 unit `offset` starts, or its surrogate pair if it is a second half.
fn byte_offset(text: &str, offset: u32) -> (usize, bool) {
    let mut units = 0;
    for (at, char) in text.char_indices() {
        if units >= offset {
            return (at, false);
        }
        units += char.len_utf16() as u32;
        if units > offset {
            return (at, true);
        }
    }
    (text.len(), false)
}

pub enum Content {
    /// This is not an item but a GC: a collected range, of which only the id and the length are used.
    Gc,
    Deleted(u32),
    String(ContentString),
    Any(Vec<Value>),
    Type(TypeId),
}

impl Content {
    pub fn read(store: &mut StructStore, decoder: &mut Decoder, info: u8) -> Self {
        match info & 0x1f {
            1 => Self::Deleted(decoder.read_var_uint()),
            4 => Self::String(ContentString::new(decoder.read_var_string())),
            7 => Self::Type(store.new_type(TypeRef::read(decoder))),
            8 => {
                let length = decoder.read_var_uint();
                let mut values = Vec::new();
                for _ in 0..length {
                    values.push(decoder.read_any());
                }
                Self::Any(values)
            }
            _ => panic!("unexpected content"),
        }
    }

    pub fn len(&self) -> u32 {
        match self {
            Self::Gc => 0,
            Self::Deleted(length) => *length,
            Self::String(string) => string.units,
            Self::Any(values) => values.len() as u32,
            Self::Type(_) => 1,
        }
    }

    pub fn is_countable(&self) -> bool {
        !matches!(self, Self::Gc | Self::Deleted(_))
    }

    /// `getContent()[index]` of a list or map item.
    pub fn at(&self, index: u32) -> ElementRef<'_> {
        match self {
            Self::Any(values) => ElementRef::Plain(&values[index as usize]),
            Self::Type(type_) => ElementRef::Type(*type_),
            Self::Deleted(_) => ElementRef::Plain(&Value::Undefined),
            Self::Gc | Self::String(_) => unreachable!("lists and maps have no text"),
        }
    }

    /// Cuts this content at `offset` and returns the right part.
    pub fn splice(&mut self, offset: u32) -> Self {
        match self {
            Self::Deleted(length) => {
                let right = *length - offset;
                *length = offset;
                Self::Deleted(right)
            }
            Self::String(string) => Self::String(string.split_off(offset)),
            Self::Any(values) => Self::Any(values.split_off(offset as usize)),
            Self::Gc | Self::Type(_) => unreachable!("only contents of several elements are split"),
        }
    }

    pub fn can_merge_with(&self, right: &Self) -> bool {
        matches!(
            (self, right),
            (Self::Deleted(_), Self::Deleted(_))
                | (Self::String(_), Self::String(_))
                | (Self::Any(_), Self::Any(_))
        )
    }

    /// Appends `right`, for which [`can_merge_with`](Self::can_merge_with) holds.
    pub fn merge_with(&mut self, right: Self) {
        match (self, right) {
            (Self::Deleted(length), Self::Deleted(right)) => *length += right,
            (Self::String(string), Self::String(right)) => {
                string.text.push_str(&right.text);
                string.units += right.units;
            }
            (Self::Any(values), Self::Any(right)) => {
                // The original's `concat` makes a new array for every merge.
                let mut merged = Vec::with_capacity(values.len() + right.len());
                merged.append(values);
                merged.extend(right);
                *values = merged;
            }
            _ => unreachable!("the contents are of the same kind"),
        }
    }

    /// The number the format gives this kind of content.
    pub fn reference(&self) -> u8 {
        match self {
            Self::Gc => 0,
            Self::Deleted(_) => 1,
            Self::String(_) => 4,
            Self::Type(_) => 7,
            Self::Any(_) => 8,
        }
    }

    pub fn write(&self, store: &StructStore, encoder: &mut Encoder, offset: u32) {
        match self {
            Self::Gc => {}
            Self::Deleted(length) => encoder.write_var_uint(length - offset),
            Self::String(string) => string.write(encoder, offset),
            Self::Any(values) => {
                let values = &values[offset as usize..];
                encoder.write_var_uint(values.len() as u32);
                for value in values {
                    encoder.write_any(value);
                }
            }
            Self::Type(type_) => encoder.write_var_uint(store.types[*type_].reference as u32),
        }
    }
}
