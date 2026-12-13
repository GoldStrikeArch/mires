//! The section codec: postcard for structure, pluggable byte compression (`Deflate`, `None`, `Lz4`).
//!
//! Every typed payload of an object file (interns, summaries, bodies, origins) is postcard
//! serialized; the sections that carry many bytes are then compressed with the object header's
//! [`Codec`]. Bodies and origins are compressed **one blob at a time** so the link step can
//! decompress exactly the reachable ones and never touch the rest, and interns as one blob loaded
//! lazily on first access. The summary index is left uncompressed: it is small, read eagerly by
//! every link, and its cost is in decoding rather than in bytes.
//!
//! [`Codec`] names the byte codec in the object header so a reader never guesses.

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::origin::OriginTable;
use super::semantic::Body;

/// The byte codec an object's compressed sections were written with.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum Codec {
    /// Append-only: postcard serializes this enum by index.
    ///
    /// Raw deflate (RFC 1951) at [`DEFLATE_LEVEL`].
    Deflate,
    /// Uncompressed raw bytes.
    None,
    /// Standard LZ4 block compression.
    Lz4,
}

/// The `miniz_oxide` compression level: 6 is zlib's default and, on postcard bytes, within a
/// percent of level 9 at a third of the time.
pub const DEFLATE_LEVEL: u8 = 6;

const LZ4_MIN_MATCH: usize = 4;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MF_LIMIT: usize = 12;
const LZ4_MAX_DISTANCE: usize = 65_535;
const LZ4_HASH_LOG: u32 = 12;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_LOG;

/// A codec failure: bytes that do not decompress, or decompressed bytes that do not decode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CodecError(pub String);

impl std::fmt::Display for CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodecError {}

impl Codec {
    /// Compresses `bytes`.
    pub fn compress(self, bytes: &[u8]) -> Vec<u8> {
        match self {
            Codec::Deflate => miniz_oxide::deflate::compress_to_vec(bytes, DEFLATE_LEVEL),
            Codec::None => bytes.to_vec(),
            Codec::Lz4 => lz4_compress(bytes),
        }
    }

    /// Decompresses `bytes`, which must expand to exactly `expected_len` bytes.
    ///
    /// The expected length is stored beside every compressed blob, so a reader can size its buffer
    /// and reject a blob that inflates to something else — the cheapest possible check that a blob
    /// reference points at the blob it was written for.
    pub fn decompress(self, bytes: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
        match self {
            Codec::Deflate => {
                let out = miniz_oxide::inflate::decompress_to_vec_with_limit(bytes, expected_len)
                    .map_err(|err| {
                    CodecError(format!("deflate stream does not inflate: {err:?}"))
                })?;
                if out.len() != expected_len {
                    return Err(CodecError(format!(
                        "deflate stream inflates to {} bytes, {expected_len} expected",
                        out.len()
                    )));
                }
                Ok(out)
            }
            Codec::None => {
                if bytes.len() != expected_len {
                    return Err(CodecError(format!(
                        "raw stream has {} bytes, {expected_len} expected",
                        bytes.len()
                    )));
                }
                Ok(bytes.to_vec())
            }
            Codec::Lz4 => lz4_decompress(bytes, expected_len),
        }
    }
}

#[inline]
fn lz4_read_u32(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
}

#[inline]
fn lz4_hash4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - LZ4_HASH_LOG)) as usize
}

#[inline]
fn lz4_push_len(out: &mut Vec<u8>, mut len: usize) {
    while len >= 255 {
        out.push(255);
        len -= 255;
    }
    out.push(len as u8);
}

fn lz4_compress(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(src.len() / 2 + 16);
    if src.len() < LZ4_MF_LIMIT {
        lz4_emit_last_literals(&mut out, src);
        return out;
    }

    let mut table = [0u32; LZ4_HASH_SIZE];
    let mf_limit = src.len() - LZ4_MF_LIMIT;
    let match_limit = src.len() - LZ4_LAST_LITERALS;
    let mut anchor = 0usize;
    let mut pos = 1usize;

    table[lz4_hash4(lz4_read_u32(src, 0))] = 0;

    while pos <= mf_limit {
        let mut step = 1usize;
        let mut search_match_nb = 1usize << 6;
        let mut found = None;

        loop {
            let cur = lz4_read_u32(src, pos);
            let h = lz4_hash4(cur);
            let candidate = table[h] as usize;
            if let Ok(p32) = u32::try_from(pos) {
                table[h] = p32;
            }
            if candidate < pos
                && pos - candidate <= LZ4_MAX_DISTANCE
                && lz4_read_u32(src, candidate) == cur
            {
                found = Some(candidate);
                break;
            }
            let next_pos = pos + step;
            search_match_nb += 1;
            step = search_match_nb >> 6;
            if next_pos > mf_limit {
                pos = next_pos;
                break;
            }
            pos = next_pos;
        }

        let Some(mut candidate) = found else {
            break;
        };

        // Extend the match backwards up to the current literal anchor.
        while pos > anchor && candidate > 0 && src[pos - 1] == src[candidate - 1] {
            pos -= 1;
            candidate -= 1;
        }

        let lit_len = pos - anchor;
        let offset = (pos - candidate) as u16;

        let mut match_end = pos + LZ4_MIN_MATCH;
        let mut cand_end = candidate + LZ4_MIN_MATCH;
        while match_end + 8 <= match_limit {
            let a = u64::from_le_bytes(
                src[match_end..match_end + 8]
                    .try_into()
                    .expect("invariant: 8-byte slice"),
            );
            let b = u64::from_le_bytes(
                src[cand_end..cand_end + 8]
                    .try_into()
                    .expect("invariant: 8-byte slice"),
            );
            if a != b {
                let common = ((a ^ b).trailing_zeros() >> 3) as usize;
                match_end += common;
                cand_end += common;
                break;
            }
            match_end += 8;
            cand_end += 8;
        }
        while match_end < match_limit && src[match_end] == src[cand_end] {
            match_end += 1;
            cand_end += 1;
        }

        let match_extra = match_end - pos - LZ4_MIN_MATCH;
        let token_lit = lit_len.min(15) as u8;
        let token_match = match_extra.min(15) as u8;
        out.push((token_lit << 4) | token_match);
        if lit_len >= 15 {
            lz4_push_len(&mut out, lit_len - 15);
        }
        out.extend_from_slice(&src[anchor..pos]);
        out.extend_from_slice(&offset.to_le_bytes());
        if match_extra >= 15 {
            lz4_push_len(&mut out, match_extra - 15);
        }

        pos = match_end;
        anchor = pos;
        if pos > mf_limit {
            break;
        }
        if let Ok(p32) = u32::try_from(pos - 2) {
            table[lz4_hash4(lz4_read_u32(src, pos - 2))] = p32;
        }
    }

    lz4_emit_last_literals(&mut out, &src[anchor..]);
    out
}

fn lz4_emit_last_literals(out: &mut Vec<u8>, literals: &[u8]) {
    let lit_len = literals.len();
    let token_lit = lit_len.min(15) as u8;
    out.push(token_lit << 4);
    if lit_len >= 15 {
        lz4_push_len(out, lit_len - 15);
    }
    out.extend_from_slice(literals);
}

fn lz4_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
    if src.is_empty() {
        return if expected_len == 0 {
            Ok(Vec::new())
        } else {
            Err(CodecError(format!(
                "lz4 stream is empty, {expected_len} bytes expected"
            )))
        };
    }

    // Any valid LZ4 block expands by at most ~255x per compressed byte, so capping preallocation
    // avoids panicking on corrupt headers while avoiding reallocations for valid streams.
    let initial_cap = expected_len.min(src.len().saturating_mul(256).saturating_add(64));
    let mut out = Vec::with_capacity(initial_cap);
    let mut pos = 0usize;

    while pos < src.len() {
        let token = src[pos];
        pos += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let extra = *src.get(pos).ok_or_else(|| {
                    CodecError("lz4 stream truncated in literal length".to_owned())
                })?;
                pos += 1;
                lit_len = lit_len
                    .checked_add(extra as usize)
                    .ok_or_else(|| CodecError("lz4 literal length overflow".to_owned()))?;
                if lit_len > expected_len - out.len() {
                    return Err(CodecError(format!(
                        "lz4 stream exceeds expected length {expected_len}"
                    )));
                }
                if extra != 255 {
                    break;
                }
            }
        }

        if lit_len > expected_len - out.len() {
            return Err(CodecError(format!(
                "lz4 stream exceeds expected length {expected_len}"
            )));
        }
        let lit_end = pos
            .checked_add(lit_len)
            .filter(|&end| end <= src.len())
            .ok_or_else(|| CodecError("lz4 stream truncated in literals".to_owned()))?;
        out.extend_from_slice(&src[pos..lit_end]);
        pos = lit_end;

        if pos == src.len() {
            if (token & 0x0f) != 0 {
                return Err(CodecError(
                    "lz4 stream truncated before match offset".to_owned(),
                ));
            }
            break;
        }

        if pos + 2 > src.len() {
            return Err(CodecError(
                "lz4 stream truncated in match offset".to_owned(),
            ));
        }
        let offset = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(CodecError(format!(
                "lz4 invalid match offset {offset} at output position {}",
                out.len()
            )));
        }

        let match_nib = (token & 0x0f) as usize;
        let mut match_len = match_nib + LZ4_MIN_MATCH;
        if match_nib == 15 {
            loop {
                let extra = *src
                    .get(pos)
                    .ok_or_else(|| CodecError("lz4 stream truncated in match length".to_owned()))?;
                pos += 1;
                match_len = match_len
                    .checked_add(extra as usize)
                    .ok_or_else(|| CodecError("lz4 match length overflow".to_owned()))?;
                if match_len > expected_len - out.len() {
                    return Err(CodecError(format!(
                        "lz4 stream exceeds expected length {expected_len}"
                    )));
                }
                if extra != 255 {
                    break;
                }
            }
        }

        if match_len > expected_len - out.len() {
            return Err(CodecError(format!(
                "lz4 stream exceeds expected length {expected_len}"
            )));
        }

        let match_start = out.len() - offset;
        if offset >= match_len {
            out.extend_from_within(match_start..match_start + match_len);
        } else if offset == 1 {
            let byte = out[match_start];
            out.resize(out.len() + match_len, byte);
        } else {
            let mut remaining = match_len;
            while remaining > 0 {
                let chunk = remaining.min(out.len() - match_start);
                out.extend_from_within(match_start..match_start + chunk);
                remaining -= chunk;
            }
        }
    }

    if out.len() != expected_len {
        return Err(CodecError(format!(
            "lz4 stream decompresses to {} bytes, {expected_len} expected",
            out.len()
        )));
    }
    Ok(out)
}

/// Serializes `value` with postcard.
pub fn encode<T: Serialize>(value: &T) -> Vec<u8> {
    postcard::to_allocvec(value).expect("every object payload type serializes with postcard")
}

/// Deserializes a postcard `T` out of `bytes`, which must be consumed exactly.
pub fn decode<T: DeserializeOwned>(bytes: &[u8], what: &str) -> Result<T, CodecError> {
    let (value, rest) = postcard::take_from_bytes::<T>(bytes)
        .map_err(|err| CodecError(format!("corrupt {what} (postcard: {err})")))?;
    if !rest.is_empty() {
        return Err(CodecError(format!(
            "corrupt {what}: {} trailing bytes after the postcard payload",
            rest.len()
        )));
    }
    Ok(value)
}

/// A body's postcard bytes: what the object stores (deflated) and what its content hash is of.
pub fn encode_body(body: &Body) -> Vec<u8> {
    encode(body)
}

pub fn decode_body(bytes: &[u8]) -> Result<Body, CodecError> {
    decode(bytes, "JIR body")
}

pub fn encode_origins(origins: &OriginTable) -> Vec<u8> {
    encode(origins)
}

pub fn decode_origins(bytes: &[u8]) -> Result<OriginTable, CodecError> {
    decode(bytes, "JIR origin table")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deflate_round_trips_and_checks_the_length() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 13) as u8).collect();
        let packed = Codec::Deflate.compress(&data);
        assert!(packed.len() < data.len());
        assert_eq!(
            Codec::Deflate.decompress(&packed, data.len()).unwrap(),
            data
        );
        assert!(Codec::Deflate.decompress(&packed, data.len() - 1).is_err());
        assert!(Codec::Deflate.decompress(&packed, data.len() + 1).is_err());
        assert!(Codec::Deflate
            .decompress(&packed[..packed.len() / 2], data.len())
            .is_err());
    }

    #[test]
    fn empty_input_round_trips() {
        for codec in [Codec::Deflate, Codec::None, Codec::Lz4] {
            let packed = codec.compress(b"");
            assert_eq!(codec.decompress(&packed, 0).unwrap(), Vec::<u8>::new());
            assert!(codec.decompress(&packed, 1).is_err());
        }
    }

    #[test]
    fn codec_none_round_trips_and_checks_length() {
        let data = b"hello mires raw codec";
        let packed = Codec::None.compress(data);
        assert_eq!(packed.as_slice(), data);
        assert_eq!(Codec::None.decompress(&packed, data.len()).unwrap(), data);
        assert!(Codec::None.decompress(&packed, data.len() - 1).is_err());
        assert!(Codec::None.decompress(&packed, data.len() + 1).is_err());
    }

    #[test]
    fn lz4_round_trips_edge_lengths_and_patterns() {
        // Short inputs (< 12 bytes) and literal-length boundary sizes.
        for len in [
            0usize, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 269, 270, 271,
        ] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
            let packed = Codec::Lz4.compress(&data);
            assert_eq!(
                Codec::Lz4.decompress(&packed, data.len()).unwrap(),
                data,
                "len={len}"
            );
        }

        // Single-byte RLE (offset == 1).
        let rle1 = vec![0xAAu8; 10_000];
        let packed_rle1 = Codec::Lz4.compress(&rle1);
        assert!(
            packed_rle1.len() < 100,
            "expected tight RLE compression, got {} bytes",
            packed_rle1.len()
        );
        assert_eq!(
            Codec::Lz4.decompress(&packed_rle1, rle1.len()).unwrap(),
            rle1
        );

        // Multi-byte overlapping RLE (offset == 2, 3, 7).
        for period in [2usize, 3, 7, 13] {
            let data: Vec<u8> = (0..8192).map(|i| (i % period) as u8).collect();
            let packed = Codec::Lz4.compress(&data);
            assert!(packed.len() < data.len() / 10, "period={period}");
            assert_eq!(
                Codec::Lz4.decompress(&packed, data.len()).unwrap(),
                data,
                "period={period}"
            );
        }

        // Pseudo-random incompressible data (xorshift64) exceeding 64 KiB window.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = Vec::with_capacity(90_000);
        for _ in 0..90_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            random.push((state >> 56) as u8);
        }
        let packed_rand = Codec::Lz4.compress(&random);
        assert_eq!(
            Codec::Lz4.decompress(&packed_rand, random.len()).unwrap(),
            random
        );

        // Postcard-like structured data (repeated field records + long window).
        let records: Vec<(u32, String, Vec<u8>)> = (0..400u32)
            .map(|i| {
                (
                    i,
                    format!("core::slice::iter::Iter$h{:04x}", i % 19),
                    vec![(i % 7) as u8; (i % 23) as usize],
                )
            })
            .collect();
        let postcard_bytes = encode(&records);
        let packed_pc = Codec::Lz4.compress(&postcard_bytes);
        assert!(packed_pc.len() < postcard_bytes.len());
        assert_eq!(
            Codec::Lz4
                .decompress(&packed_pc, postcard_bytes.len())
                .unwrap(),
            postcard_bytes
        );
    }

    #[test]
    fn lz4_rejects_corrupt_truncated_and_mismatched_streams() {
        let data: Vec<u8> = (0..5000u32).map(|i| (i % 13) as u8).collect();
        let packed = Codec::Lz4.compress(&data);
        assert!(Codec::Lz4.decompress(&packed, data.len() - 1).is_err());
        assert!(Codec::Lz4.decompress(&packed, data.len() + 1).is_err());

        // Every strict prefix of a compressed stream must fail cleanly.
        for cut in 0..packed.len() {
            assert!(
                Codec::Lz4.decompress(&packed[..cut], data.len()).is_err(),
                "prefix len {cut} unexpectedly succeeded"
            );
        }

        // Zero match offset.
        assert!(Codec::Lz4.decompress(&[0x10, 0x41, 0x00, 0x00], 5).is_err());
        // Out-of-bounds match offset (offset 5 when only 1 byte emitted).
        assert!(Codec::Lz4.decompress(&[0x10, 0x41, 0x05, 0x00], 5).is_err());
        // Truncated literal-length continuation.
        assert!(Codec::Lz4.decompress(&[0xf0], 20).is_err());
        assert!(Codec::Lz4.decompress(&[0xf0, 0xff], 300).is_err());
        // Truncated match-length continuation.
        assert!(Codec::Lz4
            .decompress(&[0x1f, 0x41, 0x01, 0x00], 30)
            .is_err());
        // Truncated 1-byte match offset.
        assert!(Codec::Lz4.decompress(&[0x10, 0x41, 0x01], 5).is_err());
        // Non-zero match nibble on final literal-only token.
        assert!(Codec::Lz4.decompress(&[0x11, 0x41], 1).is_err());
        // Corrupt header asking for huge output from tiny stream does not OOM or panic.
        assert!(Codec::Lz4.decompress(&[0x10, 0x41], usize::MAX).is_err());
    }

    #[test]
    fn codec_wire_discriminants_are_append_only() {
        assert_eq!(encode(&Codec::Deflate), vec![0]);
        assert_eq!(encode(&Codec::None), vec![1]);
        assert_eq!(encode(&Codec::Lz4), vec![2]);
    }

    #[test]
    fn decode_rejects_trailing_bytes() {
        let mut bytes = encode(&(1u32, "x".to_owned()));
        assert_eq!(
            decode::<(u32, String)>(&bytes, "pair").unwrap(),
            (1, "x".to_owned())
        );
        bytes.push(0);
        let err = decode::<(u32, String)>(&bytes, "pair").unwrap_err();
        assert!(err.0.contains("trailing"), "{err}");
    }
}
