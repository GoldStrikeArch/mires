//! National and line-drawing character sets, and the four slots a terminal designates them to.

#[derive(Clone, Copy)]
pub enum Charset {
    LineDrawing,
    British,
    Dutch,
    Finnish,
    French,
    FrenchCanadian,
    German,
    Italian,
    NorwegianDanish,
    Spanish,
    Swedish,
    Swiss,
}

impl Charset {
    /// The set for the final byte of a designation such as `ESC ( 0`. US ASCII, `B`, needs none.
    pub fn designated_by(final_byte: char) -> Option<Self> {
        Some(match final_byte {
            '0' => Self::LineDrawing,
            'A' => Self::British,
            '4' => Self::Dutch,
            '5' | 'C' => Self::Finnish,
            'R' => Self::French,
            'Q' => Self::FrenchCanadian,
            'K' => Self::German,
            'Y' => Self::Italian,
            '6' | 'E' => Self::NorwegianDanish,
            'Z' => Self::Spanish,
            '7' | 'H' => Self::Swedish,
            '=' => Self::Swiss,
            _ => return None,
        })
    }

    /// The replacement of a character, if the set has one.
    pub fn translate(self, char: char) -> Option<char> {
        let replacement = match self {
            Self::LineDrawing => match char {
                '`' => '◆',
                'a' => '▒',
                'b' => '␉',
                'c' => '␌',
                'd' => '␍',
                'e' => '␊',
                'f' => '°',
                'g' => '±',
                'h' => '␤',
                'i' => '␋',
                'j' => '┘',
                'k' => '┐',
                'l' => '┌',
                'm' => '└',
                'n' => '┼',
                'o' => '⎺',
                'p' => '⎻',
                'q' => '─',
                'r' => '⎼',
                's' => '⎽',
                't' => '├',
                'u' => '┤',
                'v' => '┴',
                'w' => '┬',
                'x' => '│',
                'y' => '≤',
                'z' => '≥',
                '{' => 'π',
                '|' => '≠',
                '}' => '£',
                '~' => '·',
                _ => return None,
            },
            Self::British => match char {
                '#' => '£',
                _ => return None,
            },
            Self::Dutch => match char {
                '#' => '£',
                '@' => '¾',
                '[' => 'i',
                '\\' => '½',
                ']' => '|',
                '{' => '¨',
                '|' => 'f',
                '}' => '¼',
                '~' => '´',
                _ => return None,
            },
            Self::Finnish => match char {
                '[' => 'Ä',
                '\\' => 'Ö',
                ']' => 'Å',
                '^' => 'Ü',
                '`' => 'é',
                '{' => 'ä',
                '|' => 'ö',
                '}' => 'å',
                '~' => 'ü',
                _ => return None,
            },
            Self::French => match char {
                '#' => '£',
                '@' => 'à',
                '[' => '°',
                '\\' => 'ç',
                ']' => '§',
                '{' => 'é',
                '|' => 'ù',
                '}' => 'è',
                '~' => '¨',
                _ => return None,
            },
            Self::FrenchCanadian => match char {
                '@' => 'à',
                '[' => 'â',
                '\\' => 'ç',
                ']' => 'ê',
                '^' => 'î',
                '`' => 'ô',
                '{' => 'é',
                '|' => 'ù',
                '}' => 'è',
                '~' => 'û',
                _ => return None,
            },
            Self::German => match char {
                '@' => '§',
                '[' => 'Ä',
                '\\' => 'Ö',
                ']' => 'Ü',
                '{' => 'ä',
                '|' => 'ö',
                '}' => 'ü',
                '~' => 'ß',
                _ => return None,
            },
            Self::Italian => match char {
                '#' => '£',
                '@' => '§',
                '[' => '°',
                '\\' => 'ç',
                ']' => 'é',
                '`' => 'ù',
                '{' => 'à',
                '|' => 'ò',
                '}' => 'è',
                '~' => 'ì',
                _ => return None,
            },
            Self::NorwegianDanish => match char {
                '@' => 'Ä',
                '[' => 'Æ',
                '\\' => 'Ø',
                ']' => 'Å',
                '^' => 'Ü',
                '`' => 'ä',
                '{' => 'æ',
                '|' => 'ø',
                '}' => 'å',
                '~' => 'ü',
                _ => return None,
            },
            Self::Spanish => match char {
                '#' => '£',
                '@' => '§',
                '[' => '¡',
                '\\' => 'Ñ',
                ']' => '¿',
                '{' => '°',
                '|' => 'ñ',
                '}' => 'ç',
                _ => return None,
            },
            Self::Swedish => match char {
                '@' => 'É',
                '[' => 'Ä',
                '\\' => 'Ö',
                ']' => 'Å',
                '^' => 'Ü',
                '`' => 'é',
                '{' => 'ä',
                '|' => 'ö',
                '}' => 'å',
                '~' => 'ü',
                _ => return None,
            },
            Self::Swiss => match char {
                '#' => 'ù',
                '@' => 'à',
                '[' => 'é',
                '\\' => 'ç',
                ']' => 'ê',
                '^' => 'î',
                '_' => 'è',
                '`' => 'ô',
                '{' => 'ä',
                '|' => 'ö',
                '}' => 'ü',
                '~' => 'û',
                _ => return None,
            },
        };
        Some(replacement)
    }
}

/// The designated sets G0 to G3 and the one in use.
#[derive(Default)]
pub struct CharsetService {
    pub charset: Option<Charset>,
    level: usize,
    charsets: [Option<Charset>; 4],
}

impl CharsetService {
    pub fn set_level(&mut self, level: usize) {
        self.level = level;
        self.charset = self.charsets[level];
    }

    pub fn designate(&mut self, level: usize, charset: Option<Charset>) {
        self.charsets[level] = charset;
        if self.level == level {
            self.charset = charset;
        }
    }
}
