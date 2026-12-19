//! Safe cryptographically secure random byte generation for Mires programs.
//!
//! On JavaScript targets (`cfg(mires)`), [`fill_bytes`] delegates to the host WebCrypto CSPRNG
//! (`globalThis.crypto.getRandomValues`) and automatically chunks requests larger than 65,536
//! bytes so large fills never hit WebCrypto's `QuotaExceededError` limit.
//!
//! On native host targets (`cfg(not(mires))`, e.g. `cargo test`), non-empty fills fail closed
//! with [`RandomError`] instead of silently returning predictable pseudo-random bytes.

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

/// Fills `dest` with random bytes, returning `0` on success or a non-zero error code on failure.
///
/// On `cfg(mires)` targets, delegates to `__rt.js_getrandom_bytes` (`crypto.getRandomValues`),
/// chunking buffers larger than 65,536 bytes automatically.
///
/// On native host targets (`cfg(not(mires))`), fills `dest` via a lightweight `#![no_std]`
/// SplitMix64 generator so unit tests running natively under `cargo test` work without extra
/// dependencies.
#[cfg(mires)]
#[expect(
    unsafe_code,
    reason = "FFI call to runtime CSPRNG primitive `__rt.js_getrandom_bytes`"
)]
pub fn fill_random_bytes(dest: &mut [u8]) -> u32 {
    unsafe extern "C-unwind" {
        fn js_getrandom_bytes(ptr: *mut u8, len: usize) -> u32;
    }
    // SAFETY: `dest` is a valid mutable byte slice of length `dest.len()`;
    // `__rt.js_getrandom_bytes` writes at most `dest.len()` bytes and returns 0
    // immediately when `dest.len() == 0`.
    unsafe { js_getrandom_bytes(dest.as_mut_ptr(), dest.len()) }
}

/// Fills `dest` with cryptographically secure random bytes, returning `0` on success or a non-zero
/// error code on failure.
///
/// On native host targets (`cfg(not(mires))`), there is no `#![no_std]` OS CSPRNG available, so
/// non-empty fills fail closed with a non-zero error code instead of silently returning weak
/// pseudo-random bytes.
#[cfg(not(mires))]
pub fn fill_random_bytes(dest: &mut [u8]) -> u32 {
    const HOST_CSPRNG_UNAVAILABLE: u32 = 0x0002_0001;
    if dest.is_empty() {
        0
    } else {
        HOST_CSPRNG_UNAVAILABLE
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
    match NonZeroU32::new(fill_random_bytes(dest)) {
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
    fn fill_bytes_empty_succeeds_and_non_empty_fails_closed_on_host() {
        let mut empty = [];
        fill_bytes(&mut empty).expect("empty fill must succeed");

        let mut buf = [0u8; 32];
        let err = fill_bytes(&mut buf)
            .expect_err("non-empty fill must fail closed on non-mires host builds");
        assert_ne!(err.code(), 0);
        assert_eq!(buf, [0u8; 32]);

        let mut large = vec![0u8; 70_000];
        assert!(fill_bytes(&mut large).is_err());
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
