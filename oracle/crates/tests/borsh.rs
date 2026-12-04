use borsh::{BorshDeserialize, BorshSerialize};
use std::collections::BTreeMap;

#[derive(Debug, PartialEq, BorshSerialize, BorshDeserialize)]
enum Action {
    Ping,
    Transfer { to: String, amount: u64 },
    Batch(Vec<u32>),
}

#[derive(Debug, PartialEq, BorshSerialize, BorshDeserialize)]
struct Envelope {
    version: u8,
    nonce: u64,
    hash: [u8; 4],
    memo: Option<String>,
    meta: BTreeMap<String, i32>,
    actions: Vec<Action>,
}

#[test]
fn borsh_serialize_deserialize_and_wire_layout() {
    let mut meta = BTreeMap::new();
    meta.insert("gas".to_owned(), 21_000);
    meta.insert("priority".to_owned(), -5);

    let env = Envelope {
        version: 3,
        nonce: 0x0102_0304_0506_0708,
        hash: [0xDE, 0xAD, 0xBE, 0xEF],
        memo: Some("café 🦀".to_owned()),
        meta,
        actions: vec![
            Action::Ping,
            Action::Transfer {
                to: "alice.near".to_owned(),
                amount: 1_000_000_000,
            },
            Action::Batch(vec![10, 20, 30]),
        ],
    };

    let bytes = borsh::to_vec(&env).unwrap();
    // Version byte + little-endian u64 nonce + 4-byte hash prefix.
    assert_eq!(bytes[0], 3);
    assert_eq!(&bytes[1..9], &0x0102_0304_0506_0708u64.to_le_bytes());
    assert_eq!(&bytes[9..13], &[0xDE, 0xAD, 0xBE, 0xEF]);

    let decoded = Envelope::try_from_slice(&bytes).unwrap();
    assert_eq!(decoded, env);

    // Truncated input must fail cleanly.
    assert!(Envelope::try_from_slice(&bytes[..bytes.len() - 3]).is_err());
}
