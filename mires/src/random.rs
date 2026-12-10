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

/// Fills `dest` with random bytes, returning `0` on success or a non-zero error code on failure.
///
/// On `cfg(mires)` targets, delegates to `__rt.js_getrandom_bytes` (`crypto.getRandomValues`),
/// chunking buffers larger than 65,536 bytes automatically.
///
/// On native host targets (`cfg(not(mires))`), fills `dest` via a lightweight `#![no_std]`
/// SplitMix64 generator so unit tests running natively under `cargo test` work without extra
/// dependencies.
#[cfg(not(mires))]
pub fn fill_random_bytes(dest: &mut [u8]) -> u32 {
    use core::sync::atomic::{AtomicU32, Ordering};

    static HOST_SEED_LO: AtomicU32 = AtomicU32::new(0x7f4a_7c15);
    static HOST_SEED_HI: AtomicU32 = AtomicU32::new(0x9e37_79b9);

    #[inline]
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    if dest.is_empty() {
        return 0;
    }
    let lo = HOST_SEED_LO.fetch_add(1, Ordering::Relaxed);
    let hi = HOST_SEED_HI.fetch_add(0x9e37_79b9, Ordering::Relaxed);
    let mut state = u64::from(lo) | (u64::from(hi) << 32);
    for chunk in dest.chunks_mut(8) {
        state = splitmix64(state);
        let bytes = state.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    0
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
