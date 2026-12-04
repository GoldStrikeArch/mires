#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use sha2::{Digest, Sha256, Sha512};
use std::hint::black_box;

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn build_buffer(len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    let mut state: u32 = 0x1234_5678;
    for slot in &mut buf {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *slot = (state >> 24) as u8;
    }
    buf
}

pub fn run_once() -> u32 {
    let payload = black_box(build_buffer(16_384));
    let mut h: u32 = 0x811c_9dc5;

    // 1. Multi-block one-shot SHA-256 + SHA-512 over 16 KB.
    let d256 = Sha256::digest(&payload);
    let d512 = Sha512::digest(&payload);
    h = fnv1a_step(h, &d256);
    h = fnv1a_step(h, &d512);

    // 2. Streaming chunked updates crossing 64B and 128B block boundaries.
    let mut s256 = Sha256::new();
    let mut s512 = Sha512::new();
    let mut off = 0usize;
    let mut step = 13usize;
    while off < payload.len() {
        let end = (off + step).min(payload.len());
        s256.update(&payload[off..end]);
        s512.update(&payload[off..end]);
        off = end;
        step = ((step * 3 + 7) % 317) + 1;
    }
    let sd256 = s256.finalize();
    let sd512 = s512.finalize();
    assert_eq!(
        sd256.as_slice(),
        d256.as_slice(),
        "streaming sha256 mismatch"
    );
    assert_eq!(
        sd512.as_slice(),
        d512.as_slice(),
        "streaming sha512 mismatch"
    );

    // 3. Iterated hash chain (32 rounds SHA-256 + 16 rounds SHA-512).
    let mut cur256 = [0u8; 32];
    cur256.copy_from_slice(&sd256);
    for _ in 0..32 {
        let next = Sha256::digest(cur256);
        cur256.copy_from_slice(&next);
    }
    h = fnv1a_step(h, &cur256);

    let mut cur512 = [0u8; 64];
    cur512.copy_from_slice(&sd512);
    for _ in 0..16 {
        let next = Sha512::digest(cur512);
        cur512.copy_from_slice(&next);
    }
    h = fnv1a_step(h, &cur512);

    h
}

pub fn run_iters(iters: u32) -> u32 {
    let mut acc: u32 = 0;
    for i in 0..iters {
        acc = acc.wrapping_add(run_once() ^ i);
    }
    black_box(acc)
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(mires)]
#[mires::js_export(raw)]
pub fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_checksum() -> u32 {
    run_once()
}

#[cfg(all(target_arch = "wasm32", not(mires)))]
#[unsafe(no_mangle)]
pub extern "C" fn bench_run(iters: u32) -> u32 {
    run_iters(iters)
}
