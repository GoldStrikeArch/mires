//! Safe cryptographically secure random byte generation for Mires programs.
//!
//! On JavaScript targets (`cfg(mires)`), [`fill_bytes`] delegates to the host WebCrypto CSPRNG
//! (`globalThis.crypto.getRandomValues`) and automatically chunks requests larger than 65,536
//! bytes so large fills never hit WebCrypto's `QuotaExceededError` limit.
//!
//! On native host targets (`cfg(not(mires))`, e.g. `cargo test`), [`fill_bytes`] uses a
//! deterministic `#![no_std]` fallback so unit tests run cleanly without target-specific setup.

use alloc::string::ToString;
use core::fmt;
use core::num::NonZeroU32;

use crate::JsError;

/// Error returned by [`fill_bytes`] when the host environment cannot supply cryptographically
/// secure random bytes (for example, when `globalThis.crypto.getRandomValues` is unavailable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RandomError {
    code: NonZeroU32,
}

impl RandomError {
    /// Returns the non-zero numeric error code reported by the runtime primitive.
    #[must_use]
    pub const fn code(self) -> u32 {
        self.code.get()
    }

    /// Returns the non-zero numeric error code as a [`NonZeroU32`].
    #[must_use]
    pub const fn non_zero_code(self) -> NonZeroU32 {
        self.code
    }
}

impl fmt::Display for RandomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cryptographically secure random bytes unavailable (code 0x{:08x})",
            self.code.get()
        )
    }
}

impl core::error::Error for RandomError {}

impl From<RandomError> for JsError {
    fn from(error: RandomError) -> Self {
        Self::new(error.to_string())
    }
}

/// Fills `dest` with cryptographically secure random bytes from the host WebCrypto CSPRNG.
///
/// Requests larger than 65,536 bytes are automatically split into WebCrypto-compliant chunks.
/// An empty slice succeeds immediately without querying the host RNG.
///
/// # Errors
///
/// Returns [`RandomError`] if `globalThis.crypto.getRandomValues` is unavailable or fails in the
/// host JavaScript environment.
pub fn fill_bytes(dest: &mut [u8]) -> Result<(), RandomError> {
    match NonZeroU32::new(mires_js::fill_random_bytes(dest)) {
        None => Ok(()),
        Some(code) => Err(RandomError { code }),
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;

    use super::*;

    #[test]
    fn fill_bytes_handles_empty_small_distinct_and_large_buffers() {
        let mut empty = [];
        fill_bytes(&mut empty).expect("empty fill must succeed");

        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        fill_bytes(&mut a).expect("first fill must succeed");
        fill_bytes(&mut b).expect("second fill must succeed");
        assert!(a.iter().any(|&byte| byte != 0));
        assert!(b.iter().any(|&byte| byte != 0));
        assert_ne!(a, b);

        let mut large = vec![0u8; 70_000];
        fill_bytes(&mut large).expect("large fill > 65536 bytes must succeed");
        assert!(large[..65_536].iter().any(|&byte| byte != 0));
        assert!(large[65_536..].iter().any(|&byte| byte != 0));
    }

    #[test]
    fn random_error_implements_display_error_and_js_error_conversion() {
        let code = NonZeroU32::new(0x0002_0001).expect("non-zero");
        let err = RandomError { code };
        assert_eq!(err.code(), 0x0002_0001);
        assert_eq!(err.non_zero_code(), code);
        assert_eq!(
            core::mem::size_of::<Result<(), RandomError>>(),
            core::mem::size_of::<u32>()
        );
        let rendered = format!("{err}");
        assert!(rendered.contains("0x00020001"), "{rendered}");
        let dyn_err: &dyn core::error::Error = &err;
        assert_eq!(format!("{dyn_err}"), rendered);
        let js_err: JsError = err.into();
        assert_eq!(js_err.message(), rendered);
    }
}
