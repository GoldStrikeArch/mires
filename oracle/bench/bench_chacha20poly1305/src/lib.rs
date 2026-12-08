#![cfg_attr(not(all(target_arch = "wasm32", not(mires))), forbid(unsafe_code))]

use chacha20poly1305::aead::{Aead, AeadInPlace, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Key, Nonce, XChaCha20Poly1305, XNonce};
use std::hint::black_box;

const PACKET_SIZES: [usize; 3] = [64, 1_024, 8_192];

fn fnv1a_step(mut h: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn fill_deterministic(len: usize, mut state: u32) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    for slot in &mut buf {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *slot = (state >> 24) as u8;
    }
    buf
}

pub fn run_once() -> u32 {
    let key_bytes: [u8; 32] = black_box([
        0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e,
        0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b, 0x9c, 0x9d,
        0x9e, 0x9f,
    ]);
    let cipher = ChaCha20Poly1305::new(Key::from_slice(&key_bytes));
    let xcipher = XChaCha20Poly1305::new(Key::from_slice(&key_bytes));

    let mut h: u32 = 0x811c_9dc5;

    // 1. ChaCha20-Poly1305 across 64 B, 1 KB, and 8 KB packets with AAD + tamper checks.
    for (idx, &len) in PACKET_SIZES.iter().enumerate() {
        let mut nonce_bytes: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        nonce_bytes[11] = nonce_bytes[11].wrapping_add(idx as u8);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let plaintext = fill_deterministic(len, 0x1357_9bdfu32.wrapping_add(idx as u32 * 97));
        let aad = fill_deterministic(48 + idx * 17, 0x2468_ace0u32.wrapping_add(idx as u32 * 31));

        let ciphertext = cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext.as_slice(),
                    aad: aad.as_slice(),
                },
            )
            .expect("ChaCha20Poly1305 encrypt");
        assert_eq!(ciphertext.len(), plaintext.len() + 16);
        h = fnv1a_step(h, &ciphertext);

        let decrypted = cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext.as_slice(),
                    aad: aad.as_slice(),
                },
            )
            .expect("ChaCha20Poly1305 decrypt");
        assert_eq!(decrypted, plaintext, "ChaCha20Poly1305 round-trip mismatch");

        let mut bad_ct = ciphertext;
        bad_ct[len / 2] ^= 0x01;
        assert!(
            cipher
                .decrypt(
                    nonce,
                    Payload {
                        msg: bad_ct.as_slice(),
                        aad: aad.as_slice(),
                    },
                )
                .is_err(),
            "flipped ciphertext bit must fail Poly1305 authentication"
        );
        bad_ct[len / 2] ^= 0x01;

        let mut bad_aad = aad;
        let flip_pos = idx % bad_aad.len();
        bad_aad[flip_pos] ^= 0x80;
        assert!(
            cipher
                .decrypt(
                    nonce,
                    Payload {
                        msg: bad_ct.as_slice(),
                        aad: bad_aad.as_slice(),
                    },
                )
                .is_err(),
            "flipped AAD bit must fail Poly1305 authentication"
        );
    }

    // 2. XChaCha20-Poly1305 (24-byte nonce HChaCha20 subkey derivation) on 1 KB packet.
    let xnonce_bytes: [u8; 24] = [
        0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e,
        0x4f, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57,
    ];
    let xnonce = XNonce::from_slice(&xnonce_bytes);
    let xplain = fill_deterministic(1_024, 0xdead_beef);
    let xaad = b"mires-xchacha20poly1305-header-v1";
    let xct = xcipher
        .encrypt(
            xnonce,
            Payload {
                msg: xplain.as_slice(),
                aad: xaad.as_slice(),
            },
        )
        .expect("XChaCha20Poly1305 encrypt");
    h = fnv1a_step(h, &xct);
    let xpt = xcipher
        .decrypt(
            xnonce,
            Payload {
                msg: xct.as_slice(),
                aad: xaad.as_slice(),
            },
        )
        .expect("XChaCha20Poly1305 decrypt");
    assert_eq!(xpt, xplain, "XChaCha20Poly1305 round-trip mismatch");

    // 3. In-place detached-tag round-trip over 4 KB using XChaCha20Poly1305.
    let mut xnonce_inplace = xnonce_bytes;
    xnonce_inplace[23] ^= 0x5a;
    let xnonce_det = XNonce::from_slice(&xnonce_inplace);
    let orig_4k = fill_deterministic(4_096, 0x7654_3210);
    let mut buf = orig_4k.clone();
    let det_aad = b"detached-frame-4k";

    let tag = xcipher
        .encrypt_in_place_detached(xnonce_det, det_aad, &mut buf)
        .expect("encrypt_in_place_detached");
    h = fnv1a_step(h, &buf);
    h = fnv1a_step(h, &tag);

    xcipher
        .decrypt_in_place_detached(xnonce_det, det_aad, &mut buf, &tag)
        .expect("decrypt_in_place_detached");
    assert_eq!(buf, orig_4k, "detached in-place round-trip mismatch");

    let mut bad_tag = tag;
    bad_tag[15] ^= 0x01;
    assert!(
        xcipher
            .decrypt_in_place_detached(xnonce_det, det_aad, &mut buf, &bad_tag)
            .is_err(),
        "flipped detached tag bit must fail authentication"
    );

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
