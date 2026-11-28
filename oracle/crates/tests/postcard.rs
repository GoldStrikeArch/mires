use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Packet {
    id: u32,
    name: String,
    values: Vec<i64>,
    active: bool,
}

#[test]
fn postcard_roundtrip() {
    let orig = Packet {
        id: 42,
        name: "mires-postcard".into(),
        values: vec![-1, 0, 123456789, -987654321],
        active: true,
    };
    let bytes = postcard::to_allocvec(&orig).unwrap();
    let decoded: Packet = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, orig);
}
