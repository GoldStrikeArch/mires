use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Payload {
    tag: String,
    counts: Vec<u64>,
    flag: Option<bool>,
}

#[test]
fn ciborium_cbor_roundtrip() {
    let orig = Payload {
        tag: "cbor-mires".into(),
        counts: vec![0, 1, 255, 65536, 1_000_000],
        flag: Some(true),
    };
    let mut buf = Vec::new();
    ciborium::into_writer(&orig, &mut buf).unwrap();
    let decoded: Payload = ciborium::from_reader(buf.as_slice()).unwrap();
    assert_eq!(decoded, orig);
}
