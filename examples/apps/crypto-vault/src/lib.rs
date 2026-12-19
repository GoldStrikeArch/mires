#![forbid(unsafe_code)]

//! Wasm-Free End-to-End Encrypted Local Vault (`crypto-vault`).
//!
//! Combines `ed25519-dalek` (pure Rust, no SIMD/asm) + `chacha20poly1305` + `hkdf` + `sha2` +
//! `hmac` + `postcard` + `uuid` + `zeroize` + `getrandom` (`mires::random`) + `mires` under
//! `#![forbid(unsafe_code)]` to stress heavy `u64`/`u128` elliptic-curve & AEAD math,
//! `GenericArray`/`typenum`, `ptr::write_volatile` zeroization, zero-config WebCrypto CSPRNG,
//! and binary envelope FFI (`Vec<u8>` & `JsUint8Array`).

mod vault;

use std::collections::BTreeMap;

use mires::prelude::*;
use mires::JsUint8Array;
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub use vault::OpenedEntry;

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct VaultSuiteReport {
    pub entry_count: u32,
    pub total_wire_bytes: u32,
    pub largest_secret_bytes: u32,
    pub tamper_checks_passed: u32,
    pub zeroize_verified: bool,
    pub sample_envelope: Vec<u8>,
    pub sample_opened: OpenedEntry,
    pub master_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct LiveSealResult {
    pub entry_id: String,
    pub signer_pubkey_hex: String,
    pub wire_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct CsprngReport {
    pub getrandom_distinct: bool,
    pub mires_random_distinct: bool,
    pub large_chunk_len: u32,
    pub large_head_nonzero: u32,
    pub large_tail_nonzero: u32,
    pub uuid_a: String,
    pub uuid_b: String,
    pub uuids_distinct: bool,
}

/// Deterministic test-vector suite (24 entries, HKDF + postcard + ChaCha20-Poly1305 + Ed25519 +
/// HMAC + 5 tamper rejection tests + `zeroize` volatile scrub) yielding a bit-exact SHA-256 digest
/// across native Rust, Node (V8), and Bun (JSC).
#[js_export(rename_all = "camelCase")]
pub fn run_deterministic_vault_suite() -> Result<VaultSuiteReport, JsError> {
    let master_secret = b"mires-phase-4c-deterministic-master-key-2026!";
    let entry_count = 24u32;

    let mut master_hasher = Sha256::new();
    let mut total_wire_bytes = 0u32;
    let mut largest_secret_bytes = 0u32;
    let mut sample_envelope = Vec::new();
    let mut sample_opened: Option<OpenedEntry> = None;

    for i in 0..entry_count {
        // Deterministic UUID v4-shaped bytes derived via SHA-256
        let id_hash = Sha256::digest(format!("vault-entry-uuid-{i}").as_bytes());
        let mut uuid_bytes = [0u8; 16];
        uuid_bytes.copy_from_slice(&id_hash[..16]);
        uuid_bytes[6] = (uuid_bytes[6] & 0x0f) | 0x40;
        uuid_bytes[8] = (uuid_bytes[8] & 0x3f) | 0x80;
        let id = Uuid::from_bytes(uuid_bytes);

        let salt_hash = Sha256::digest(format!("vault-salt-{i}").as_bytes());
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&salt_hash[..16]);

        let nonce_hash = Sha256::digest(format!("vault-nonce-{i}").as_bytes());
        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&nonce_hash[..12]);

        let secret_bytes: Vec<u8> = match i % 4 {
            0 if i == 0 => Vec::new(), // edge case: empty secret
            1 => format!("s3cr3t-tok3n-{i}-🚀-日本語-über").into_bytes(),
            2 => (0..256usize)
                .map(|b| ((b * 31 + i as usize * 17) & 0xff) as u8)
                .collect(),
            _ => {
                let len = if i == 23 {
                    4096
                } else {
                    512 + (i as usize) * 37
                };
                (0..len)
                    .map(|b| ((b.wrapping_mul(131) ^ (i as usize * 53)) & 0xff) as u8)
                    .collect()
            }
        };
        largest_secret_bytes = largest_secret_bytes.max(secret_bytes.len() as u32);

        let mut metadata = BTreeMap::new();
        metadata.insert(
            String::from("env"),
            String::from(if i % 2 == 0 { "prod" } else { "staging" }),
        );
        metadata.insert(String::from("region"), format!("zone-{}", i % 5));
        metadata.insert(String::from("owner"), String::from("vault-svc"));

        let entry = vault::SecretEntry {
            id,
            label: format!("Credential #{i:02} — Vault Key"),
            username: format!("svc_{i:02}@mires.local"),
            secret_bytes,
            tags: vec![
                String::from("e2ee"),
                format!("tier-{}", i % 3),
                String::from("zero-wasm"),
            ],
            revision: u64::from(i) * 10 + 1,
            metadata,
        };

        let (wire, env_struct) =
            vault::seal_entry_raw(master_secret, &entry, u64::from(i) + 100, salt, nonce)?;
        total_wire_bytes += wire.len() as u32;
        master_hasher.update((wire.len() as u32).to_le_bytes());
        master_hasher.update(&wire);

        // Full round-trip decrypt & authenticate
        let (opened_entry, opened_header) = vault::open_entry_raw(master_secret, &wire)?;
        if opened_entry != entry {
            return Err(JsError::new(format!("entry {i} round-trip mismatch")));
        }

        if i == 1 {
            sample_envelope = wire.clone();
            sample_opened = Some(vault::entry_to_opened(&opened_entry, &opened_header));
        }

        // Run comprehensive 5-way tamper checks on entry #1
        if i == 1 {
            let mut tampered_ct = env_struct.clone();
            tampered_ct.ciphertext[0] ^= 0x01;
            let ct_wire =
                postcard::to_allocvec(&tampered_ct).map_err(|e| JsError::new(e.to_string()))?;
            if vault::open_entry_raw(master_secret, &ct_wire).is_ok() {
                return Err(JsError::new("tampered ciphertext was not rejected"));
            }

            let mut tampered_sig = env_struct.clone();
            tampered_sig.signature[0] ^= 0x80;
            let sig_wire =
                postcard::to_allocvec(&tampered_sig).map_err(|e| JsError::new(e.to_string()))?;
            if vault::open_entry_raw(master_secret, &sig_wire).is_ok() {
                return Err(JsError::new("tampered Ed25519 signature was not rejected"));
            }

            let mut tampered_mac = env_struct.clone();
            tampered_mac.hmac_tag[31] ^= 0x40;
            let mac_wire =
                postcard::to_allocvec(&tampered_mac).map_err(|e| JsError::new(e.to_string()))?;
            if vault::open_entry_raw(master_secret, &mac_wire).is_ok() {
                return Err(JsError::new("tampered HMAC tag was not rejected"));
            }

            let mut tampered_aad = env_struct.clone();
            tampered_aad.header.sequence += 1;
            let aad_wire =
                postcard::to_allocvec(&tampered_aad).map_err(|e| JsError::new(e.to_string()))?;
            if vault::open_entry_raw(master_secret, &aad_wire).is_ok() {
                return Err(JsError::new("tampered header AAD was not rejected"));
            }

            if vault::open_entry_raw(b"wrong-master-secret!", &wire).is_ok() {
                return Err(JsError::new("wrong master secret was not rejected"));
            }
        }
    }

    let zeroize_verified = vault::verify_zeroization_mechanics();
    if !zeroize_verified {
        return Err(JsError::new("zeroize volatile scrubbing check failed"));
    }

    let master_sha256 = vault::hex_encode(&master_hasher.finalize());
    Ok(VaultSuiteReport {
        entry_count,
        total_wire_bytes,
        largest_secret_bytes,
        tamper_checks_passed: 5,
        zeroize_verified,
        sample_envelope,
        sample_opened: sample_opened.ok_or_else(|| JsError::new("missing sample entry"))?,
        master_sha256,
    })
}

/// Deterministic single-entry seal (for interactive cross-engine verification).
#[js_export(rename_all = "camelCase")]
pub fn seal_entry_deterministic(
    master_secret: &str,
    label: &str,
    username: &str,
    secret_text: &str,
    sequence: u64,
) -> Result<Vec<u8>, JsError> {
    let salt_h = Sha256::digest(format!("det-salt-{sequence}-{label}").as_bytes());
    let mut salt = [0u8; 16];
    salt.copy_from_slice(&salt_h[..16]);

    let nonce_h = Sha256::digest(format!("det-nonce-{sequence}-{username}").as_bytes());
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&nonce_h[..12]);

    let id_h = Sha256::digest(format!("det-id-{sequence}-{label}").as_bytes());
    let mut uuid_bytes = [0u8; 16];
    uuid_bytes.copy_from_slice(&id_h[..16]);
    uuid_bytes[6] = (uuid_bytes[6] & 0x0f) | 0x40;
    uuid_bytes[8] = (uuid_bytes[8] & 0x3f) | 0x80;

    let entry = vault::SecretEntry {
        id: Uuid::from_bytes(uuid_bytes),
        label: label.to_owned(),
        username: username.to_owned(),
        secret_bytes: secret_text.as_bytes().to_vec(),
        tags: vec![String::from("deterministic")],
        revision: 1,
        metadata: BTreeMap::new(),
    };

    let (wire, _) = vault::seal_entry_raw(master_secret.as_bytes(), &entry, sequence, salt, nonce)?;
    Ok(wire)
}

/// Opens and strictly verifies a binary `Vec<u8>` envelope (HMAC + Ed25519 + ChaCha20-Poly1305).
#[js_export(rename_all = "camelCase")]
pub fn open_entry(master_secret: &str, wire_bytes: Vec<u8>) -> Result<OpenedEntry, JsError> {
    let (entry, header) = vault::open_entry_raw(master_secret.as_bytes(), &wire_bytes)?;
    Ok(vault::entry_to_opened(&entry, &header))
}

/// Live WebCrypto CSPRNG mode: generates fresh random salt, AEAD nonce (`getrandom::fill`), and
/// UUID v4 (`uuid/rng-getrandom`), returning the signed & encrypted envelope as `Vec<u8>`.
#[js_export(rename_all = "camelCase")]
pub fn seal_entry_live(
    master_secret: &str,
    label: &str,
    username: &str,
    secret_text: &str,
) -> Result<LiveSealResult, JsError> {
    let mut salt = [0u8; 16];
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut salt).map_err(|e| JsError::new(format!("getrandom salt failed: {e}")))?;
    getrandom::fill(&mut nonce)
        .map_err(|e| JsError::new(format!("getrandom nonce failed: {e}")))?;

    let entry_id = Uuid::new_v4();
    let mut metadata = BTreeMap::new();
    metadata.insert(String::from("mode"), String::from("live-csprng"));

    let entry = vault::SecretEntry {
        id: entry_id,
        label: label.to_owned(),
        username: username.to_owned(),
        secret_bytes: secret_text.as_bytes().to_vec(),
        tags: vec![String::from("live"), String::from("webcrypto")],
        revision: 1,
        metadata,
    };

    let (wire, env) = vault::seal_entry_raw(master_secret.as_bytes(), &entry, 1, salt, nonce)?;
    Ok(LiveSealResult {
        entry_id: entry_id.to_string(),
        signer_pubkey_hex: vault::hex_encode(&env.header.signer_pubkey),
        wire_bytes: wire,
    })
}

/// Live CSPRNG seal returning a JS `Uint8Array` directly via `JsUint8Array::from_slice`.
#[js_export(rename_all = "camelCase")]
pub fn seal_entry_live_uint8(
    master_secret: &str,
    label: &str,
    username: &str,
    secret_text: &str,
) -> Result<JsValue, JsError> {
    let res = seal_entry_live(master_secret, label, username, secret_text)?;
    Ok(JsUint8Array::from_slice(&res.wire_bytes).as_value())
}

/// Opens a signed encrypted vault envelope directly from a JS `Uint8Array`.
#[js_export(rename_all = "camelCase")]
pub fn open_entry_uint8(master_secret: &str, buf: JsValue) -> Result<OpenedEntry, JsError> {
    let view = JsUint8Array::try_from(buf)
        .map_err(|_| JsError::new("expected Uint8Array vault envelope"))?;
    let wire = view.to_vec();
    let (entry, header) = vault::open_entry_raw(master_secret.as_bytes(), &wire)?;
    Ok(vault::entry_to_opened(&entry, &header))
}

/// Exercises zero-config `getrandom`, `mires::random::fill_bytes` (including >65,536-byte
/// WebCrypto chunking), and `Uuid::new_v4()` live CSPRNG entropy.
#[js_export(rename_all = "camelCase")]
pub fn verify_csprng_entropy() -> Result<CsprngReport, JsError> {
    let mut g1 = [0u8; 32];
    let mut g2 = [0u8; 32];
    getrandom::fill(&mut g1).map_err(|e| JsError::new(format!("getrandom 1: {e}")))?;
    getrandom::fill(&mut g2).map_err(|e| JsError::new(format!("getrandom 2: {e}")))?;

    let mut m1 = [0u8; 32];
    let mut m2 = [0u8; 32];
    mires::random::fill_bytes(&mut m1)?;
    mires::random::fill_bytes(&mut m2)?;

    let mut large = vec![0u8; 70_000];
    mires::random::fill_bytes(&mut large)?;
    let head_nz = large[..65_536].iter().filter(|&&b| b != 0).count() as u32;
    let tail_nz = large[65_536..].iter().filter(|&&b| b != 0).count() as u32;

    let uuid_a = Uuid::new_v4().to_string();
    let uuid_b = Uuid::new_v4().to_string();

    Ok(CsprngReport {
        getrandom_distinct: g1 != g2 && g1.iter().any(|&b| b != 0),
        mires_random_distinct: m1 != m2 && m1.iter().any(|&b| b != 0),
        large_chunk_len: large.len() as u32,
        large_head_nonzero: head_nz,
        large_tail_nonzero: tail_nz,
        uuids_distinct: uuid_a != uuid_b,
        uuid_a,
        uuid_b,
    })
}

/// Computes SHA-256 hex digest of a byte slice (useful for verifying wire bytes from JS).
#[js_export(rename_all = "camelCase")]
pub fn sha256_bytes(bytes: Vec<u8>) -> String {
    vault::sha256_hex(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_vault_suite_seals_verifies_rejects_tamper_and_zeroizes() {
        let r1 = run_deterministic_vault_suite().expect("suite 1");
        let r2 = run_deterministic_vault_suite().expect("suite 2");
        assert_eq!(r1, r2);
        assert_eq!(r1.entry_count, 24);
        assert_eq!(r1.largest_secret_bytes, 4096);
        assert_eq!(r1.tamper_checks_passed, 5);
        assert!(r1.zeroize_verified);
        assert_eq!(r1.master_sha256.len(), 64);

        let reopened = open_entry(
            "mires-phase-4c-deterministic-master-key-2026!",
            r1.sample_envelope.clone(),
        )
        .expect("reopen sample envelope");
        assert_eq!(reopened, r1.sample_opened);

        println!("CRYPTO_VAULT_DIGEST={}", r1.master_sha256);
    }

    #[test]
    fn live_csprng_mode_generates_distinct_envelopes_and_round_trips() {
        let secret = "live-vault-passphrase-🔑";
        let s1 = seal_entry_live(secret, "API Key", "alice", "token-alpha-999").expect("seal 1");
        let s2 = seal_entry_live(secret, "API Key", "alice", "token-alpha-999").expect("seal 2");
        assert_ne!(s1.entry_id, s2.entry_id);
        assert_ne!(s1.wire_bytes, s2.wire_bytes);

        let o1 = open_entry(secret, s1.wire_bytes).expect("open 1");
        let o2 = open_entry(secret, s2.wire_bytes).expect("open 2");
        assert_eq!(o1.secret_preview, "token-alpha-999");
        assert_eq!(o2.secret_preview, "token-alpha-999");

        #[cfg(mires)]
        {
            let rng = verify_csprng_entropy().expect("csprng check");
            assert!(rng.getrandom_distinct);
            assert!(rng.mires_random_distinct);
            assert_eq!(rng.large_chunk_len, 70_000);
            assert!(rng.large_head_nonzero > 60_000);
            assert!(rng.large_tail_nonzero > 4_000);
            assert!(rng.uuids_distinct);
        }
        #[cfg(not(mires))]
        {
            // On native host targets, `mires::random::fill_bytes` intentionally fails closed
            // rather than falling back to non-cryptographic entropy.
            assert!(verify_csprng_entropy().is_err());
        }
    }

    #[test]
    fn deterministic_single_entry_rejects_wrong_key_and_corruption() {
        let mut wire = seal_entry_deterministic("pw-1", "SSH", "root", "ed25519-priv-payload", 7)
            .expect("seal");
        let ok = open_entry("pw-1", wire.clone()).expect("open");
        assert_eq!(ok.label, "SSH");
        assert_eq!(ok.secret_preview, "ed25519-priv-payload");

        assert!(open_entry("pw-2", wire.clone()).is_err());
        let mid = wire.len() / 2;
        wire[mid] ^= 0x01;
        assert!(open_entry("pw-1", wire).is_err());
    }
}
