#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use flate2::read::{DeflateDecoder, ZlibDecoder};
use flate2::write::{DeflateEncoder, ZlibEncoder};
use flate2::Compression;
use std::hint::black_box;
use std::io::{Read, Write};

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn build_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(8192);
    for i in 0u32..64 {
        let line = format!(
            "{{\"id\":{i},\"service\":\"edge-router-{}\",\"region\":\"eu-west-{}\",\"status\":{},\"latency_us\":{},\"msg\":\"request completed cleanly with cached route\"}}\n",
            i % 7,
            i % 4,
            if i % 11 == 0 { 201 } else { 200 },
            120 + (i.wrapping_mul(37) % 900),
        );
        out.extend_from_slice(line.as_bytes());
    }
    out
}

pub fn run_once() -> u32 {
    let input = black_box(build_payload());
    let mut h: u32 = 0x811c_9dc5;

    // 1. Zlib default-level (level 6) compress + decompress round-trip.
    let mut zenc = ZlibEncoder::new(Vec::with_capacity(input.len() / 2), Compression::default());
    zenc.write_all(&input).expect("zlib write");
    let zcomp = zenc.finish().expect("zlib finish");
    h = h.wrapping_add(zcomp.len() as u32);
    h = fnv1a_step(h, &zcomp);

    let mut zdec = ZlibDecoder::new(zcomp.as_slice());
    let mut zout = Vec::with_capacity(input.len());
    zdec.read_to_end(&mut zout).expect("zlib decode");
    assert_eq!(zout, input, "zlib round-trip mismatch");
    h = fnv1a_step(h, &zout[..256]);

    // 2. Raw DEFLATE fast-level compress + decompress round-trip.
    let mut denc = DeflateEncoder::new(Vec::with_capacity(input.len() / 2), Compression::fast());
    denc.write_all(&input).expect("deflate write");
    let dcomp = denc.finish().expect("deflate finish");
    h = h.wrapping_add((dcomp.len() as u32).wrapping_mul(31));
    h = fnv1a_step(h, &dcomp);

    let mut ddec = DeflateDecoder::new(dcomp.as_slice());
    let mut dout = Vec::with_capacity(input.len());
    ddec.read_to_end(&mut dout).expect("deflate decode");
    assert_eq!(dout, input, "deflate round-trip mismatch");
    h = fnv1a_step(h, &dout[dout.len() - 256..]);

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
