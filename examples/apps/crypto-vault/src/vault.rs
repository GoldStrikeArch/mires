#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{ChaCha20Poly1305, Nonce};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use hkdf::Hkdf;
use hmac::{Hmac, Mac};
use mires::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

type HmacSha256 = Hmac<Sha256>;

const ENVELOPE_MAGIC: [u8; 4] = *b"MVLT";
const ENVELOPE_VERSION: u8 = 1;

#[derive(Zeroize, ZeroizeOnDrop)]
pub struct DerivedVaultKeys {
    pub aead_key: [u8; 32],
    pub mac_key: [u8; 32],
    pub ed25519_seed: [u8; 32],
}

impl DerivedVaultKeys {
    pub fn derive(master_secret: &[u8], salt: &[u8; 16]) -> Result<Self, JsError> {
        let hk = Hkdf::<Sha256>::new(Some(salt), master_secret);
        let mut aead_key = [0u8; 32];
        let mut mac_key = [0u8; 32];
        let mut ed25519_seed = [0u8; 32];
        hk.expand(b"mires-vault/v1/chacha20poly1305", &mut aead_key)
            .map_err(|_| JsError::new("hkdf expand aead_key failed"))?;
        hk.expand(b"mires-vault/v1/hmac-audit", &mut mac_key)
            .map_err(|_| JsError::new("hkdf expand mac_key failed"))?;
        hk.expand(b"mires-vault/v1/ed25519-signer", &mut ed25519_seed)
            .map_err(|_| JsError::new("hkdf expand ed25519_seed failed"))?;
        Ok(Self {
            aead_key,
            mac_key,
            ed25519_seed,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Zeroize, ZeroizeOnDrop)]
pub struct SecretEntry {
    #[zeroize(skip)]
    pub id: Uuid,
    pub label: String,
    pub username: String,
    pub secret_bytes: Vec<u8>,
    pub tags: Vec<String>,
    pub revision: u64,
    #[zeroize(skip)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvelopeHeader {
    pub magic: [u8; 4],
    pub version: u8,
    pub sequence: u64,
    pub entry_id: Uuid,
    pub signer_pubkey: [u8; 32],
    pub salt: [u8; 16],
    pub nonce: [u8; 12],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedEnvelope {
    pub header: EnvelopeHeader,
    pub ciphertext: Vec<u8>,
    pub signature: Vec<u8>, // 64-byte Ed25519 signature
    pub hmac_tag: [u8; 32],
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[js_export(rename_all = "camelCase")]
pub struct OpenedEntry {
    pub entry_id: String,
    pub label: String,
    pub username: String,
    pub secret_len: u32,
    pub secret_preview: String,
    pub tags: Vec<String>,
    pub revision: u64,
    pub sequence: u64,
    pub signer_pubkey_hex: String,
    pub metadata_count: u32,
}

fn transcript_digest(aad_bytes: &[u8], ciphertext: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"MVLT-SIG-v1");
    hasher.update((aad_bytes.len() as u32).to_le_bytes());
    hasher.update(aad_bytes);
    hasher.update((ciphertext.len() as u32).to_le_bytes());
    hasher.update(ciphertext);
    let out = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

fn compute_hmac(
    mac_key: &[u8; 32],
    aad_bytes: &[u8],
    ciphertext: &[u8],
    sig: &[u8],
) -> Result<[u8; 32], JsError> {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(mac_key)
        .map_err(|_| JsError::new("hmac init failed"))?;
    mac.update(b"MVLT-MAC-v1");
    mac.update(aad_bytes);
    mac.update(ciphertext);
    mac.update(sig);
    let out = mac.finalize().into_bytes();
    let mut tag = [0u8; 32];
    tag.copy_from_slice(&out);
    Ok(tag)
}

pub fn seal_entry_raw(
    master_secret: &[u8],
    entry: &SecretEntry,
    sequence: u64,
    salt: [u8; 16],
    nonce_bytes: [u8; 12],
) -> Result<(Vec<u8>, SignedEnvelope), JsError> {
    let keys = DerivedVaultKeys::derive(master_secret, &salt)?;
    let signing_key = SigningKey::from_bytes(&keys.ed25519_seed);
    let verifying_key = signing_key.verifying_key();

    let header = EnvelopeHeader {
        magic: ENVELOPE_MAGIC,
        version: ENVELOPE_VERSION,
        sequence,
        entry_id: entry.id,
        signer_pubkey: verifying_key.to_bytes(),
        salt,
        nonce: nonce_bytes,
    };

    let aad_bytes = postcard::to_allocvec(&header)
        .map_err(|e| JsError::new(format!("postcard header encode failed: {e}")))?;
    let plaintext = Zeroizing::new(
        postcard::to_allocvec(entry)
            .map_err(|e| JsError::new(format!("postcard entry encode failed: {e}")))?,
    );

    let cipher = ChaCha20Poly1305::new((&keys.aead_key).into());
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext.as_slice(),
                aad: aad_bytes.as_slice(),
            },
        )
        .map_err(|_| JsError::new("ChaCha20-Poly1305 encryption failed"))?;

    let transcript = transcript_digest(&aad_bytes, &ciphertext);
    let signature = signing_key.sign(&transcript);
    let sig_vec = signature.to_bytes().to_vec();
    let hmac_tag = compute_hmac(&keys.mac_key, &aad_bytes, &ciphertext, &sig_vec)?;

    let envelope = SignedEnvelope {
        header,
        ciphertext,
        signature: sig_vec,
        hmac_tag,
    };
    let wire = postcard::to_allocvec(&envelope)
        .map_err(|e| JsError::new(format!("postcard envelope encode failed: {e}")))?;
    Ok((wire, envelope))
}

pub fn open_entry_raw(
    master_secret: &[u8],
    wire: &[u8],
) -> Result<(SecretEntry, EnvelopeHeader), JsError> {
    let envelope: SignedEnvelope = postcard::from_bytes(wire)
        .map_err(|e| JsError::new(format!("postcard envelope decode failed: {e}")))?;

    if envelope.header.magic != ENVELOPE_MAGIC || envelope.header.version != ENVELOPE_VERSION {
        return Err(JsError::new("invalid vault envelope magic or version"));
    }

    let keys = DerivedVaultKeys::derive(master_secret, &envelope.header.salt)?;
    let expected_signing = SigningKey::from_bytes(&keys.ed25519_seed);
    let expected_vk = expected_signing.verifying_key();

    if envelope.header.signer_pubkey != expected_vk.to_bytes() {
        return Err(JsError::new("signer public key mismatch"));
    }

    let aad_bytes = postcard::to_allocvec(&envelope.header)
        .map_err(|e| JsError::new(format!("postcard header re-encode failed: {e}")))?;

    // 1. Verify HMAC-SHA256 audit tag
    let mut mac = <HmacSha256 as Mac>::new_from_slice(&keys.mac_key)
        .map_err(|_| JsError::new("hmac init failed"))?;
    mac.update(b"MVLT-MAC-v1");
    mac.update(&aad_bytes);
    mac.update(&envelope.ciphertext);
    mac.update(&envelope.signature);
    mac.verify_slice(&envelope.hmac_tag)
        .map_err(|_| JsError::new("HMAC-SHA256 audit tag verification failed"))?;

    // 2. Strictly verify Ed25519 signature
    let sig_arr: [u8; 64] = envelope
        .signature
        .as_slice()
        .try_into()
        .map_err(|_| JsError::new("invalid Ed25519 signature length"))?;
    let sig = Signature::from_bytes(&sig_arr);
    let vk = VerifyingKey::from_bytes(&envelope.header.signer_pubkey)
        .map_err(|_| JsError::new("invalid Ed25519 public key"))?;
    let transcript = transcript_digest(&aad_bytes, &envelope.ciphertext);
    vk.verify_strict(&transcript, &sig)
        .map_err(|_| JsError::new("Ed25519 signature verification failed"))?;

    // 3. Decrypt & authenticate ChaCha20-Poly1305 AEAD payload
    let cipher = ChaCha20Poly1305::new((&keys.aead_key).into());
    let nonce = Nonce::from_slice(&envelope.header.nonce);
    let plaintext = Zeroizing::new(
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: envelope.ciphertext.as_slice(),
                    aad: aad_bytes.as_slice(),
                },
            )
            .map_err(|_| JsError::new("ChaCha20-Poly1305 AEAD decryption failed"))?,
    );

    let entry: SecretEntry = postcard::from_bytes(&plaintext)
        .map_err(|e| JsError::new(format!("postcard entry decode failed: {e}")))?;
    if entry.id != envelope.header.entry_id {
        return Err(JsError::new(
            "entry UUID mismatch between header and payload",
        ));
    }

    Ok((entry, envelope.header))
}

/// Verifies `zeroize`'s `ptr::write_volatile` scrubbing on fixed arrays, heap buffers, and derived structs.
pub fn verify_zeroization_mechanics() -> bool {
    #[derive(Zeroize)]
    struct SensitiveMaterial {
        key: [u8; 32],
        token: Vec<u8>,
        counter: u64,
    }

    let mut mat = SensitiveMaterial {
        key: [0xA5; 32],
        token: vec![0x5A; 96],
        counter: 0xDEAD_BEEF_CAFE_BABE,
    };
    mat.zeroize();
    let struct_clean = mat.key.iter().all(|&b| b == 0) && mat.token.is_empty() && mat.counter == 0;

    let mut scratch = [0xFFu8; 64];
    scratch.zeroize();
    let array_clean = scratch.iter().all(|&b| b == 0);

    let mut boxed_vec = Zeroizing::new(vec![0x77u8; 128]);
    boxed_vec.as_mut_slice().zeroize();
    let slice_clean = boxed_vec.iter().all(|&b| b == 0);

    struct_clean && array_clean && slice_clean
}

pub fn entry_to_opened(entry: &SecretEntry, header: &EnvelopeHeader) -> OpenedEntry {
    let preview = match std::str::from_utf8(&entry.secret_bytes) {
        Ok(s) => s.chars().take(32).collect(),
        Err(_) => format!(
            "bin:{}",
            hex_encode(&entry.secret_bytes[..entry.secret_bytes.len().min(12)])
        ),
    };
    OpenedEntry {
        entry_id: entry.id.to_string(),
        label: entry.label.clone(),
        username: entry.username.clone(),
        secret_len: entry.secret_bytes.len() as u32,
        secret_preview: preview,
        tags: entry.tags.clone(),
        revision: entry.revision,
        sequence: header.sequence,
        signer_pubkey_hex: hex_encode(&header.signer_pubkey),
        metadata_count: entry.metadata.len() as u32,
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex_encode(&digest)
}
