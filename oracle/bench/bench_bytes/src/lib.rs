#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use bytes::{Buf, BufMut, Bytes, BytesMut};
use std::hint::black_box;

const PAYLOAD: &[u8] = b"mires-bytes-framed-packet-payload-0123456789abcdef-XYZ";

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let mut h: u32 = 0x811c_9dc5;

    // 1. BytesMut framed encoding, splitting, and freezing (shared refcounted slices)
    let mut buf = BytesMut::with_capacity(4096);
    for seq in 0u32..32 {
        buf.put_u32(seq.wrapping_mul(0x9e37_79b9));
        buf.put_u16_le((seq as u16) ^ 0xA55A);
        buf.put_i64(-((seq as i64) * 1009 + 7));
        buf.put_slice(black_box(PAYLOAD));
    }

    let frame_len = 4 + 2 + 8 + PAYLOAD.len();
    let mut frames: Vec<Bytes> = Vec::with_capacity(32);
    for _ in 0..16 {
        let head = buf.split_to(frame_len);
        frames.push(head.freeze());
    }
    let tail_mut = buf.split_off(8 * frame_len);
    let mid_frozen = buf.freeze();
    let tail_frozen = tail_mut.freeze();
    for i in 0..8 {
        frames.push(mid_frozen.slice(i * frame_len..(i + 1) * frame_len));
        frames.push(tail_frozen.slice(i * frame_len..(i + 1) * frame_len));
    }

    // 2. Bit-tagged `Bytes::from(Vec<u8>)` (exercises `_live_addrs` bit-tagged heap pointer path)
    for i in 0u32..16 {
        let mut owned = Vec::with_capacity(96);
        owned.extend_from_slice(&i.to_be_bytes());
        owned.extend_from_slice(PAYLOAD);
        owned.push((i & 0xFF) as u8);
        let tagged = Bytes::from(owned);
        let cloned = tagged.clone();
        let sub = cloned.slice(4..4 + PAYLOAD.len());
        h = fnv1a_step(h, &sub);
        h = h.wrapping_add(u32::from(tagged[tagged.len() - 1]));
    }

    // 3. Decode all 32 split/sliced frames with `Buf`
    for mut frame in frames {
        let a = frame.get_u32();
        let b = u32::from(frame.get_u16_le());
        let c = frame.get_i64();
        h = h.wrapping_add(a ^ b ^ (c as u32) ^ ((c >> 32) as u32));
        h = fnv1a_step(h, &frame);
    }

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
