/// The text of a node. Positions in it count UTF-16 units, the string itself is UTF-8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Text {
    string: String,
    units: usize,
}

impl Text {
    pub fn new(string: String) -> Self {
        let units = string.encode_utf16().count();
        Text { string, units }
    }

    pub fn as_str(&self) -> &str {
        &self.string
    }

    /// The length in UTF-16 units.
    pub fn len(&self) -> usize {
        self.units
    }

    pub fn concat(&self, other: &Text) -> Text {
        Text {
            string: [self.as_str(), other.as_str()].concat(),
            units: self.units + other.units,
        }
    }

    /// The text between two offsets.
    pub fn cut(&self, from: usize, to: usize) -> Text {
        let start = self.byte_offset(from);
        let end = self.byte_offset(to);
        Text {
            string: self.string[start..end].to_owned(),
            units: to - from,
        }
    }

    /// The byte offset of the first character that starts at or after `offset`.
    fn byte_offset(&self, offset: usize) -> usize {
        if self.units == self.string.len() || offset == 0 {
            return offset;
        }
        let mut units = 0;
        for (byte, char) in self.string.char_indices() {
            if units >= offset {
                return byte;
            }
            units += char.len_utf16();
        }
        self.string.len()
    }

    /// Whether `offset` is in the middle of a character that takes two units.
    pub fn splits_pair(&self, offset: usize) -> bool {
        let mut units = 0;
        for char in self.string.chars() {
            if units >= offset {
                break;
            }
            units += char.len_utf16();
        }
        units > offset
    }

    /// The length of the common start of two texts, in whole characters.
    pub fn common_prefix(&self, other: &Text) -> usize {
        common_units(self.string.chars(), other.string.chars())
    }

    /// The length of the common end of two texts, in whole characters.
    pub fn common_suffix(&self, other: &Text) -> usize {
        common_units(self.string.chars().rev(), other.string.chars().rev())
    }
}

fn common_units(a: impl Iterator<Item = char>, b: impl Iterator<Item = char>) -> usize {
    a.zip(b)
        .take_while(|(a, b)| a == b)
        .map(|(char, _)| char.len_utf16())
        .sum()
}
