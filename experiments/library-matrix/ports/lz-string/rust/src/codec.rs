//! Variable-width LZ codes are sent least significant bit first, into words
//! whose first bit occupies the most significant position.
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

#[derive(Clone, Copy, PartialEq)]
pub enum Format {
    Raw,
    Utf16,
    Base64,
    Uri,
    Bytes,
}

const BASE64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
const URI: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-$";

fn reverse_alphabet(alphabet: &[u8]) -> HashMap<u16, u16> {
    alphabet
        .iter()
        .enumerate()
        .map(|(index, &unit)| (u16::from(unit), index as u16))
        .collect()
}

static BASE64_VALUES: LazyLock<HashMap<u16, u16>> = LazyLock::new(|| reverse_alphabet(BASE64));
static URI_VALUES: LazyLock<HashMap<u16, u16>> = LazyLock::new(|| reverse_alphabet(URI));

impl Format {
    fn width(self) -> u32 {
        match self {
            Self::Utf16 => 15,
            Self::Base64 | Self::Uri => 6,
            _ => 16,
        }
    }
}

struct Writer {
    width: u32,
    used: u32,
    word: u16,
    words: Vec<u16>,
}
impl Writer {
    fn bits(&mut self, count: u32, mut value: usize) {
        for _ in 0..count {
            self.word = (self.word << 1) | (value as u16 & 1);
            self.used += 1;
            if self.used == self.width {
                self.words.push(self.word);
                self.word = 0;
                self.used = 0;
            }
            value >>= 1;
        }
    }
}

struct Width {
    bits: u32,
    left: usize,
}
impl Width {
    fn advance(&mut self) {
        self.left -= 1;
        if self.left == 0 {
            self.left = 1 << self.bits;
            self.bits += 1;
        }
    }
}

/// The phrases seen so far, by text. `pending` holds the units that have a code but were not yet sent.
struct Dictionary {
    codes: HashMap<Vec<u16>, usize>,
    pending: HashSet<Vec<u16>>,
    next: usize,
}
impl Dictionary {
    /// Every phrase takes a number, but the JS dictionary is an ordinary object: assigning
    /// "__proto__" does not create an own key.
    fn add(&mut self, phrase: Vec<u16>) {
        if !phrase.iter().copied().eq("__proto__".encode_utf16()) {
            self.codes.insert(phrase, self.next);
        }
        self.next += 1;
    }

    fn emit(&mut self, phrase: &[u16], writer: &mut Writer, width: &mut Width) {
        if self.pending.remove(phrase) {
            let unit = phrase[0] as usize;
            let wide = unit >= 256;
            writer.bits(width.bits, wide as usize);
            writer.bits(if wide { 16 } else { 8 }, unit);
            width.advance();
        } else {
            writer.bits(width.bits, self.codes[phrase]);
        }
        width.advance();
    }
}

pub fn compress(input: &[u16], format: Format) -> Vec<u16> {
    let mut dictionary = Dictionary {
        codes: HashMap::new(),
        pending: HashSet::new(),
        next: 3,
    };
    let mut writer = Writer {
        width: format.width(),
        used: 0,
        word: 0,
        words: Vec::new(),
    };
    let mut width = Width { bits: 2, left: 2 };
    let mut phrase = Vec::new();
    for &unit in input {
        if !dictionary.codes.contains_key(&[unit][..]) {
            dictionary.add(vec![unit]);
            dictionary.pending.insert(vec![unit]);
        }
        phrase.push(unit);
        if !dictionary.codes.contains_key(&phrase) {
            dictionary.emit(&phrase[..phrase.len() - 1], &mut writer, &mut width);
            dictionary.add(phrase);
            phrase = vec![unit];
        }
    }
    if !phrase.is_empty() {
        dictionary.emit(&phrase, &mut writer, &mut width);
    }
    writer.bits(width.bits, 2);
    writer.bits(writer.width - writer.used, 0);
    let mut output = Vec::new();
    for word in writer.words {
        match format {
            Format::Raw => output.push(word),
            Format::Utf16 => output.push(word + 32),
            Format::Base64 => output.push(BASE64[word as usize] as u16),
            Format::Uri => output.push(URI[word as usize] as u16),
            Format::Bytes => {
                output.push(word >> 8);
                output.push(word & 255);
            }
        }
    }
    if format == Format::Utf16 {
        output.push(32);
    }
    if format == Format::Base64 {
        while output.len() % 4 != 0 {
            output.push(61);
        }
    }
    output
}

struct Reader {
    words: Vec<u16>,
    width: u32,
    position: u32,
    index: usize,
}
impl Reader {
    fn bits(&mut self, count: u32) -> usize {
        let mut value = 0;
        for bit in 0..count {
            let word = self.words.get(self.index).copied().unwrap_or(0);
            self.position -= 1;
            value |= (((word >> self.position) & 1) as usize) << bit;
            if self.position == 0 {
                self.index += 1;
                self.position = self.width;
            }
        }
        value
    }
}

pub fn decompress(input: &[u16], format: Format) -> Option<Vec<u16>> {
    if input.is_empty() {
        return None;
    }
    let words = match format {
        Format::Bytes => {
            let (pairs, rest) = input.as_chunks::<2>();
            assert!(rest.is_empty(), "odd compressed byte count");
            pairs.iter().map(|pair| pair[0] << 8 | pair[1]).collect()
        }
        Format::Base64 | Format::Uri => {
            let values = if format == Format::Uri {
                &*URI_VALUES
            } else {
                &*BASE64_VALUES
            };
            input
                .iter()
                .map(|&unit| {
                    let ch = if format == Format::Uri && unit == 32 {
                        43
                    } else {
                        unit
                    };
                    values.get(&ch).copied().unwrap_or(0)
                })
                .collect()
        }
        Format::Utf16 => input.iter().map(|unit| unit.wrapping_sub(32)).collect(),
        Format::Raw => input.to_vec(),
    };
    let mut reader = Reader {
        words,
        width: format.width(),
        position: format.width(),
        index: 0,
    };
    let header = reader.bits(2);
    if header == 2 {
        return Some(Vec::new());
    }
    let mut defined = header != 3;
    let mut previous = Vec::new();
    if defined {
        previous.push(reader.bits(if header == 0 { 8 } else { 16 }) as u16);
    }
    let mut dictionary = vec![Vec::new(); 3];
    dictionary.push(previous.clone());
    let mut output = previous.clone();
    let mut width = Width { bits: 3, left: 4 };
    while reader.index < reader.words.len() {
        let mut code = reader.bits(width.bits);
        if code == 2 {
            return Some(output);
        }
        if code <= 1 {
            let unit = reader.bits(if code == 0 { 8 } else { 16 }) as u16;
            code = dictionary.len();
            dictionary.push(vec![unit]);
            width.advance();
        }
        let entry = if code < dictionary.len() && !dictionary[code].is_empty() {
            dictionary[code].clone()
        } else if code == dictionary.len() {
            if !defined {
                panic!("undefined initial phrase");
            }
            let mut phrase = previous.clone();
            phrase.push(previous[0]);
            phrase
        } else {
            return None;
        };
        output.extend_from_slice(&entry);
        if !defined {
            for &b in b"undefined" {
                previous.push(b as u16);
            }
            defined = true;
        }
        previous.push(entry[0]);
        dictionary.push(previous);
        previous = entry;
        width.advance();
    }
    Some(Vec::new())
}
