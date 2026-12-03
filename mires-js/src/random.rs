//! Host CSPRNG bridge backed by `runtime/shim.js`'s `__rt.js_getrandom_bytes`
//! (`globalThis.crypto.getRandomValues`) on `cfg(mires)` targets, with a safe `#![no_std]`
//! fallback for native host `cargo test` runs.

/// Fills `dest` with random bytes, returning `0` on success or a non-zero error code on failure.
///
/// On `cfg(mires)` targets, delegates to `__rt.js_getrandom_bytes` (`crypto.getRandomValues`),
/// chunking buffers larger than 65,536 bytes automatically.
///
/// On native host targets (`cfg(not(mires))`), fills `dest` via a lightweight `#![no_std]`
/// SplitMix64 generator so unit tests running natively under `cargo test` work without extra
/// dependencies.
#[cfg(mires)]
#[allow(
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
