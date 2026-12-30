//! Bit layout of a cell: a content word and two attribute words, plus underline and link data that
//! only some cells carry.

pub mod content {
    pub const CODEPOINT_MASK: u32 = 0x1f_ffff;
    pub const IS_COMBINED: u32 = 0x20_0000;
    pub const HAS_CONTENT: u32 = 0x3f_ffff;
    pub const WIDTH_MASK: u32 = 0xc0_0000;
    pub const WIDTH_SHIFT: u32 = 22;
}

pub mod color {
    pub const PALETTE_MASK: u32 = 0xff;
    pub const RGB_MASK: u32 = 0xff_ffff;
    pub const MODE_MASK: u32 = 0x300_0000;
    pub const MODE_P16: u32 = 0x100_0000;
    pub const MODE_P256: u32 = 0x200_0000;
    pub const MODE_RGB: u32 = 0x300_0000;
}

/// Flags of the foreground word.
pub mod fg {
    pub const INVERSE: u32 = 0x400_0000;
    pub const BOLD: u32 = 0x800_0000;
    pub const UNDERLINE: u32 = 0x1000_0000;
    pub const BLINK: u32 = 0x2000_0000;
    pub const INVISIBLE: u32 = 0x4000_0000;
    pub const STRIKETHROUGH: u32 = 0x8000_0000;
}

/// Flags of the background word.
pub mod bg {
    pub const ITALIC: u32 = 0x400_0000;
    pub const DIM: u32 = 0x800_0000;
    pub const HAS_EXTENDED: u32 = 0x1000_0000;
    pub const PROTECTED: u32 = 0x2000_0000;
    pub const OVERLINE: u32 = 0x4000_0000;
}

const UNDERLINE_STYLE_MASK: u32 = 0x1c00_0000;
const UNDERLINE_STYLE_SHIFT: u32 = 26;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum UnderlineStyle {
    None = 0,
    Single = 1,
    Double = 2,
    Curly = 3,
    Dotted = 4,
    Dashed = 5,
}

/// Underline style, underline colour and link of a cell.
#[derive(Clone, Copy, Default)]
pub struct ExtendedAttrs {
    bits: u32,
    pub url_id: u32,
}

impl ExtendedAttrs {
    /// The packed word; a linked cell reports a dashed underline.
    pub fn packed(self) -> u32 {
        if self.url_id == 0 {
            return self.bits;
        }
        (self.bits & !UNDERLINE_STYLE_MASK)
            | ((UnderlineStyle::Dashed as u32) << UNDERLINE_STYLE_SHIFT)
    }

    pub fn set_underline_style(&mut self, style: UnderlineStyle) {
        self.bits = (self.bits & !UNDERLINE_STYLE_MASK) | ((style as u32) << UNDERLINE_STYLE_SHIFT);
    }

    pub fn underline_color(self) -> u32 {
        self.bits & (color::MODE_MASK | color::RGB_MASK)
    }

    pub fn set_underline_color(&mut self, value: u32) {
        const MASK: u32 = color::MODE_MASK | color::RGB_MASK;
        self.bits = (self.bits & !MASK) | (value & MASK);
    }

    fn is_empty(self) -> bool {
        self.bits & UNDERLINE_STYLE_MASK == 0 && self.url_id == 0
    }
}

#[derive(Clone, Copy, Default)]
pub struct Attributes {
    pub fg: u32,
    pub bg: u32,
    pub extended: ExtendedAttrs,
}

impl Attributes {
    pub fn is_protected(&self) -> bool {
        self.bg & bg::PROTECTED != 0
    }

    pub fn has_extended(&self) -> bool {
        self.bg & bg::HAS_EXTENDED != 0
    }

    /// Keeps the "has extended attributes" flag in step with the extended attributes.
    pub fn update_extended(&mut self) {
        if self.extended.is_empty() {
            self.bg &= !bg::HAS_EXTENDED;
        } else {
            self.bg |= bg::HAS_EXTENDED;
        }
    }
}

/// A cell outside of a line.
#[derive(Clone, Default)]
pub struct Cell {
    pub content: u32,
    pub attributes: Attributes,
    /// Text of a cell whose content word has `IS_COMBINED`.
    pub combined: String,
}

impl Cell {
    /// An empty cell of width 1.
    pub fn null(attributes: Attributes) -> Self {
        Self::of('\0', attributes)
    }

    pub fn of(char: char, attributes: Attributes) -> Self {
        Self {
            content: u32::from(char) | (1 << content::WIDTH_SHIFT),
            attributes,
            combined: String::new(),
        }
    }

    pub fn is_combined(&self) -> bool {
        self.content & content::IS_COMBINED != 0
    }
}

/// Lone surrogates (possible in UTF-16 input) have no `char`.
pub fn to_char(codepoint: u32) -> char {
    char::from_u32(codepoint).unwrap_or(char::REPLACEMENT_CHARACTER)
}
