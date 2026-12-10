//! Validated 64-character lowercase hexadecimal SHA-256 digest newtype.

use std::borrow::Borrow;
use std::fmt;
use std::str::FromStr;

/// Reason a candidate SHA-256 hex digest was rejected by [`Sha256Hex`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Sha256HexError {
    /// Input did not have exactly 64 characters.
    InvalidLength(usize),
    /// Input contained a non-lowercase-hexadecimal character.
    InvalidChar(char),
}

impl fmt::Display for Sha256HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength(len) => {
                write!(f, "expected 64 hexadecimal characters, got {len}")
            }
            Self::InvalidChar(ch) => {
                write!(f, "invalid hexadecimal character `{ch}` in SHA-256 digest")
            }
        }
    }
}

impl std::error::Error for Sha256HexError {}

/// Validated 64-character lowercase hexadecimal SHA-256 digest (`[0-9a-f]{64}`).
///
/// Serializes transparently as a plain JSON string under `feature = "serde"` while rejecting
/// malformed digests at deserialization time.
///
/// ```compile_fail
/// use mires_config::Sha256Hex;
/// // Inner field is private so malformed digests cannot be constructed directly.
/// let _forged = Sha256Hex("not-a-sha256".to_owned());
/// ```
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "String", into = "String"))]
pub struct Sha256Hex(String);

impl Sha256Hex {
    /// Expected length of a hexadecimal SHA-256 digest in ASCII characters.
    pub const HEX_LEN: usize = 64;

    /// Strictly validate `raw` as 64 lowercase ASCII hexadecimal characters (`0-9`, `a-f`).
    ///
    /// # Errors
    ///
    /// Returns [`Sha256HexError`] if `raw` does not have length 64 or contains uppercase or
    /// non-hex characters.
    pub fn parse(raw: &str) -> Result<Self, Sha256HexError> {
        if raw.len() != Self::HEX_LEN {
            return Err(Sha256HexError::InvalidLength(raw.len()));
        }
        for ch in raw.chars() {
            if !matches!(ch, '0'..='9' | 'a'..='f') {
                return Err(Sha256HexError::InvalidChar(ch));
            }
        }
        Ok(Self(raw.to_owned()))
    }

    /// Validate `raw` after trimming whitespace, accepting uppercase or lowercase ASCII hex and
    /// normalizing to canonical lowercase.
    ///
    /// # Errors
    ///
    /// Returns [`Sha256HexError`] if the trimmed input does not have length 64 or contains
    /// non-hex characters.
    pub fn parse_normalized(raw: &str) -> Result<Self, Sha256HexError> {
        let trimmed = raw.trim();
        if trimmed.len() != Self::HEX_LEN {
            return Err(Sha256HexError::InvalidLength(trimmed.len()));
        }
        let mut out = String::with_capacity(Self::HEX_LEN);
        for ch in trimmed.chars() {
            if !ch.is_ascii_hexdigit() {
                return Err(Sha256HexError::InvalidChar(ch));
            }
            out.push(ch.to_ascii_lowercase());
        }
        Ok(Self(out))
    }

    /// Construct a [`Sha256Hex`] directly from 32 raw SHA-256 digest bytes.
    #[must_use]
    pub fn from_digest_bytes(bytes: &[u8; 32]) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(Self::HEX_LEN);
        for &byte in bytes {
            out.push(HEX[usize::from(byte >> 4)] as char);
            out.push(HEX[usize::from(byte & 0x0f)] as char);
        }
        Self(out)
    }

    /// Computes the SHA-256 digest of `bytes`.
    #[cfg(feature = "sha2")]
    #[must_use]
    pub fn digest(bytes: &[u8]) -> Self {
        use sha2::{Digest, Sha256};

        let digest = Sha256::digest(bytes);
        let bytes: [u8; 32] = digest.into();
        Self::from_digest_bytes(&bytes)
    }

    /// Borrow the 64-character lowercase hex digest string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Borrow a prefix of up to `len` ASCII hex characters (clamped to `64`).
    #[must_use]
    pub fn prefix(&self, len: usize) -> &str {
        &self.0[..len.min(Self::HEX_LEN)]
    }

    /// Consume this wrapper and return the owned hex string.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

impl AsRef<str> for Sha256Hex {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<[u8]> for Sha256Hex {
    fn as_ref(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl Borrow<str> for Sha256Hex {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Sha256Hex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Sha256Hex {
    type Err = Sha256HexError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl TryFrom<String> for Sha256Hex {
    type Error = Sha256HexError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}

impl From<Sha256Hex> for String {
    fn from(digest: Sha256Hex) -> Self {
        digest.0
    }
}

impl PartialEq<str> for Sha256Hex {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for Sha256Hex {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

impl PartialEq<String> for Sha256Hex {
    fn eq(&self, other: &String) -> bool {
        self.0 == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_strict_and_normalized_sha256_hex() {
        let lower = "0123456789abcdef".repeat(4);
        let parsed = Sha256Hex::parse(&lower).unwrap();
        assert_eq!(parsed.as_str(), lower);
        assert_eq!(parsed.to_string(), lower);
        assert_eq!(parsed.prefix(12), "0123456789ab");
        assert_eq!(parsed.prefix(100), lower);

        let upper = format!("  {} \n", lower.to_ascii_uppercase());
        assert_eq!(Sha256Hex::parse_normalized(&upper).unwrap(), parsed);
        assert!(matches!(
            Sha256Hex::parse(&lower.to_ascii_uppercase()),
            Err(Sha256HexError::InvalidChar('A'))
        ));
        assert_eq!(
            Sha256Hex::parse("deadbeef"),
            Err(Sha256HexError::InvalidLength(8))
        );
        let bad_char = format!("{}g", "0".repeat(63));
        assert_eq!(
            Sha256Hex::parse(&bad_char),
            Err(Sha256HexError::InvalidChar('g'))
        );

        let bytes = [0xab; 32];
        assert_eq!(
            Sha256Hex::from_digest_bytes(&bytes).as_str(),
            "ab".repeat(32)
        );
    }
}
