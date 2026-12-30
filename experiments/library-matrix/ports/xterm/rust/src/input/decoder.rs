//! Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
//! cut at the end of a chunk and drop byte order marks.

const BYTE_ORDER_MARK: u32 = 0xfeff;

fn is_high_surrogate(unit: u16) -> bool {
    (0xd800..=0xdbff).contains(&unit)
}

fn is_low_surrogate(unit: u16) -> bool {
    (0xdc00..=0xdfff).contains(&unit)
}

fn join_surrogates(high: u16, low: u16) -> u32 {
    (u32::from(high) - 0xd800) * 0x400 + u32::from(low) - 0xdc00 + 0x1_0000
}

/// Unpaired surrogates pass through.
#[derive(Default)]
pub struct Utf16Decoder {
    interim: u16,
}

impl Utf16Decoder {
    /// Returns the number of code points written to `target`.
    pub fn decode(&mut self, input: &[u16], target: &mut [u32]) -> usize {
        let mut size = 0;
        let mut put = |codepoint: u32| {
            target[size] = codepoint;
            size += 1;
        };
        let mut units = input.iter().copied();
        if self.interim != 0 {
            let Some(second) = units.next() else { return 0 };
            if is_low_surrogate(second) {
                put(join_surrogates(self.interim, second));
            } else {
                put(u32::from(self.interim));
                put(u32::from(second));
            }
            self.interim = 0;
        }
        while let Some(unit) = units.next() {
            if is_high_surrogate(unit) {
                let Some(second) = units.next() else {
                    self.interim = unit;
                    return size;
                };
                if is_low_surrogate(second) {
                    put(join_surrogates(unit, second));
                } else {
                    put(u32::from(unit));
                    put(u32::from(second));
                }
            } else if u32::from(unit) != BYTE_ORDER_MARK {
                put(u32::from(unit));
            }
        }
        size
    }
}

fn is_continuation(byte: u8) -> bool {
    byte & 0xc0 == 0x80
}

/// The bytes of a sequence that its first byte announces; 4 for anything that is not 2 or 3.
fn sequence_length(byte: u8) -> usize {
    if byte & 0xe0 == 0xc0 {
        2
    } else if byte & 0xf0 == 0xe0 {
        3
    } else {
        4
    }
}

/// Whether a sequence of `length` bytes may encode the code point.
fn is_valid(codepoint: u32, length: usize) -> bool {
    match length {
        2 => codepoint >= 0x80,
        3 => {
            codepoint >= 0x800
                && !(0xd800..=0xdfff).contains(&codepoint)
                && codepoint != BYTE_ORDER_MARK
        }
        _ => (0x1_0000..=0x10_ffff).contains(&codepoint),
    }
}

/// Malformed sequences are skipped.
#[derive(Default)]
pub struct Utf8Decoder {
    interim: [u8; 3],
}

impl Utf8Decoder {
    /// Completes the sequence that the last chunk cut. Returns the bytes consumed and the code
    /// point, or `None` if the chunk ends before the sequence does.
    fn finish_interim(&mut self, input: &[u8]) -> Option<(usize, Option<u32>)> {
        let length = sequence_length(self.interim[0]);
        let mut codepoint = u32::from(self.interim[0])
            & match length {
                2 => 0x1f,
                3 => 0x0f,
                _ => 0x07,
            };
        // The original looks for the end of the kept bytes by their payload, so it also stops at
        // a continuation byte 0x80 and then expects one byte too many.
        let mut position = 1;
        while let Some(payload) = self
            .interim
            .get(position)
            .map(|byte| byte & 0x3f)
            .filter(|&payload| payload != 0)
        {
            codepoint = (codepoint << 6) | u32::from(payload);
            position += 1;
        }
        let missing = length - position;
        let mut start = 0;
        while start < missing {
            let byte = *input.get(start)?;
            if !is_continuation(byte) {
                self.interim = [0; 3];
                return Some((start, None));
            }
            start += 1;
            if let Some(slot) = self.interim.get_mut(position) {
                *slot = byte;
            }
            position += 1;
            codepoint = (codepoint << 6) | u32::from(byte & 0x3f);
        }
        self.interim = [0; 3];
        if is_valid(codepoint, length) {
            Some((start, Some(codepoint)))
        } else if length == 2 {
            Some((start - 1, None))
        } else {
            Some((start, None))
        }
    }

    /// Returns the number of code points written to `target`.
    pub fn decode(&mut self, input: &[u8], target: &mut [u32]) -> usize {
        let length = input.len();
        if length == 0 {
            return 0;
        }
        let mut size = 0;
        let mut i = 0;
        if self.interim[0] != 0 {
            let Some((consumed, codepoint)) = self.finish_interim(input) else {
                return 0;
            };
            i = consumed;
            if let Some(codepoint) = codepoint {
                target[0] = codepoint;
                size = 1;
            }
        }
        while i < length {
            // ASCII, four at a time.
            while let Some(&[a, b, c, d]) = input.get(i..i + 4) {
                if i + 4 == length || (a | b | c | d) & 0x80 != 0 {
                    break;
                }
                target[size] = u32::from(a);
                target[size + 1] = u32::from(b);
                target[size + 2] = u32::from(c);
                target[size + 3] = u32::from(d);
                size += 4;
                i += 4;
            }
            let first = input[i];
            i += 1;
            if first < 0x80 {
                target[size] = u32::from(first);
                size += 1;
                continue;
            }
            if first & 0xc0 == 0x80 || first >= 0xf8 {
                continue;
            }
            let expected = sequence_length(first);
            let mut codepoint = u32::from(first) & (0x7f >> expected);
            let mut taken = 1;
            while taken < expected {
                let Some(&byte) = input.get(i) else {
                    self.interim[..taken].copy_from_slice(&input[i - taken..i]);
                    return size;
                };
                if !is_continuation(byte) {
                    break;
                }
                codepoint = (codepoint << 6) | u32::from(byte & 0x3f);
                i += 1;
                taken += 1;
            }
            if taken < expected {
                continue;
            }
            if is_valid(codepoint, expected) {
                target[size] = codepoint;
                size += 1;
            } else if expected == 2 {
                i -= 1;
            }
        }
        size
    }
}
