#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use encoding_rs::{SHIFT_JIS, UTF_16LE, UTF_8, WINDOWS_1252};
use std::hint::black_box;
use std::sync::OnceLock;

struct Corpus {
    ascii_heavy: String,
    japanese_utf8: String,
    latin_utf8: String,
    utf16le_bytes: Vec<u8>,
}

fn corpus() -> &'static Corpus {
    static DATA: OnceLock<Corpus> = OnceLock::new();
    DATA.get_or_init(|| {
        let ascii_chunk = "GET /api/v2/transcode/benchmark?encoding=utf-8&mode=fast&chunk=as_chunks HTTP/1.1\r\nHost: edge.mires.dev\r\nAccept-Charset: utf-8, shift_jis, windows-1252\r\n\r\n";
        let ascii_heavy = ascii_chunk.repeat(16);

        let jp_chunk = "日本語の文字コード変換ベンチマーク：Shift_JISとUTF-8の高速変換テスト（東京・大阪・札幌）1234567890。\n";
        let japanese_utf8 = jp_chunk.repeat(16);

        let latin_chunk = "L'été à Montréal — déjà vu, façade, naïve, über, señor, résumé, café 0123456789!\n";
        let latin_utf8 = latin_chunk.repeat(24);

        let mut utf16le_bytes = Vec::with_capacity(japanese_utf8.len() * 2);
        for unit in japanese_utf8.encode_utf16() {
            utf16le_bytes.extend_from_slice(&unit.to_le_bytes());
        }

        Corpus {
            ascii_heavy,
            japanese_utf8,
            latin_utf8,
            utf16le_bytes,
        }
    })
}

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn run_once() -> u32 {
    let data = corpus();
    let mut h: u32 = 0x811c_9dc5;

    // 1. ASCII-heavy UTF-8 decode (exercises POD `as_chunks` SIMD-fallback fast path)
    let (decoded_ascii, _, had_err_ascii) = UTF_8.decode(black_box(data.ascii_heavy.as_bytes()));
    h = fnv1a_step(h, decoded_ascii.as_bytes());
    h ^= u32::from(had_err_ascii);

    // 2. UTF-8 -> Shift_JIS -> UTF-8 roundtrip
    let (sjis, _, unmappable_sjis) = SHIFT_JIS.encode(black_box(&data.japanese_utf8));
    let (jp_back, _, had_err_jp) = SHIFT_JIS.decode(&sjis);
    h = fnv1a_step(h, &sjis);
    h = fnv1a_step(h, jp_back.as_bytes());
    h ^= (u32::from(unmappable_sjis) << 1) | (u32::from(had_err_jp) << 2);

    // 3. UTF-16LE -> UTF-8 decode
    let (u16_str, _, had_err_u16) = UTF_16LE.decode(black_box(&data.utf16le_bytes));
    h = fnv1a_step(h, u16_str.as_bytes());
    h ^= u32::from(had_err_u16) << 3;

    // 4. UTF-8 -> Windows-1252 -> UTF-8 roundtrip
    let (w1252, _, unmappable_w1252) = WINDOWS_1252.encode(black_box(&data.latin_utf8));
    let (latin_back, _, had_err_latin) = WINDOWS_1252.decode(&w1252);
    h = fnv1a_step(h, &w1252);
    h = fnv1a_step(h, latin_back.as_bytes());
    h ^ ((u32::from(unmappable_w1252) << 4) | (u32::from(had_err_latin) << 5))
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
