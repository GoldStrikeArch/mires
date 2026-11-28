use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Event {
    seq: u64,
    kind: String,
    tags: Vec<String>,
}

#[test]
fn msgpack_roundtrip() {
    let orig = Event {
        seq: 9001,
        kind: "deploy".into(),
        tags: vec!["prod".into(), "wasm".into()],
    };
    let bytes = rmp_serde::to_vec(&orig).unwrap();
    let decoded: Event = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(decoded, orig);
}
